#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
using namespace juce;

static float toDb (double p) { return (float) (10.0 * std::log10 (p + 1e-12)); }
static float lufs (double e) { return -0.691f + toDb (e); }

struct Biquad {
    double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0;
    double run (double x) { auto y = b0 * x + z1; z1 = b1 * x - a1 * y + z2; z2 = b2 * x - a2 * y; return y; }
};
// Gated loudness histogram: fixed memory, safe on the audio thread
struct Hist {
    std::array<uint32, 800> n {}; std::array<double, 800> e {};
    void clear() { n.fill (0); e.fill (0); }
    void add (double v) { auto l = lufs (v); if (l <= -70) return; auto i = jlimit (0, 799, (int) ((l + 70) * 10)); ++n[(size_t) i]; e[(size_t) i] += v; }
    int gate (float rel, double& count) const {
        double s = 0; count = 0; for (size_t i = 0; i < 800; ++i) { s += e[i]; count += n[i]; }
        if (count == 0) return 800;
        int g = jlimit (0, 799, (int) ((lufs (s / count) + rel + 70) * 10));
        count = 0; for (int i = g; i < 800; ++i) count += n[(size_t) i];
        return g; }
    float integrated() const { double c, s = 0; int g = gate (-10, c); for (int i = g; i < 800; ++i) s += e[(size_t) i]; return c > 0 ? lufs (s / c) : -70; }
    float range() const { double c; int g = gate (-20, c); if (c == 0) return 0;
        auto pct = [&] (double p) { double a = 0; for (int i = g; i < 800; ++i) { a += n[(size_t) i]; if (a >= p * c) return i * 0.1f; } return 80.0f; };
        return pct (0.95) - pct (0.10); }
};

enum { tpL, tpR, vuL, vuR, lufsM, lufsS, lufsI, gr, maxTp, lra, corr, numValues };

enum { LIM, DRIVE, COL, BARS, RANGE, ING, OUTG, REF, SL, ML, PL, SR, MR, PR, MONO, DIFF, MS, TONE, AVG, VIEW, GRAB, A4, MODE, ZOOM, SMOOTH, numSet };
static float refDb (float i) { const float r[] { -18, -14, -20 }; return r[(int) i]; }

class Analyzer : public AudioProcessor {
public:
    std::array<std::atomic<float>, numSet> set; std::atomic<float> bpm { 120 };
    std::array<std::atomic<float>, numValues> val;
    std::atomic<bool> resetFlag { true };
    AbstractFifo fifo { 16384 }; std::array<float, 16384> fl {}, fr {};

    Analyzer() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo()).withOutput ("Out", AudioChannelSet::stereo())) {
        for (auto& v : set) v = 0.0f;
        set[DRIVE] = 4; set[BARS] = 2; set[GRAB] = 1; set[SMOOTH] = 75;
        Random rng; float b0 = 0, b1 = 0, b2 = 0; double e = 0;
        for (auto& x : pink) { float w = rng.nextFloat() * 2 - 1; b0 = 0.99765f * b0 + w * 0.099046f; b1 = 0.963f * b1 + w * 0.29652f; b2 = 0.57f * b2 + w * 1.05269f;
            x = b0 + b1 + b2 + w * 0.1848f; e += x * x; }
        for (auto& x : pink) x /= (float) std::sqrt (e / (double) pink.size());
        for (int p = 0; p < 3; ++p) for (int k = 0; k < 12; ++k) {
            double t = k - 5 - (p + 1) * 0.25, x = MathConstants<double>::pi * t;
            fir[p][k] = (float) (std::sin (x) / x * (0.5 + 0.5 * std::cos (x / 6.5))); }
    }
    bool isBusesLayoutSupported (const BusesLayout& l) const override {
        return l.getMainInputChannelSet() == AudioChannelSet::stereo() && l.getMainOutputChannelSet() == AudioChannelSet::stereo(); }
    void prepareToPlay (double rate, int) override {
        sr = rate;
        for (int c = 0; c < 2; ++c) {
            double K = std::tan (MathConstants<double>::pi * 1681.974450955533 / sr), Q = 0.7071752369554196,
                   Vh = std::pow (10.0, 3.999843853973347 / 20), Vb = std::pow (Vh, 0.4996667741545416), a = 1 + K / Q + K * K;
            shelf[c] = { (Vh + Vb * K / Q + K * K) / a, 2 * (K * K - Vh) / a, (Vh - Vb * K / Q + K * K) / a, 2 * (K * K - 1) / a, (1 - K / Q + K * K) / a };
            K = std::tan (MathConstants<double>::pi * 38.13547087602444 / sr); Q = 0.5003270373238773; a = 1 + K / Q + K * K;
            high[c] = { 1, -2, 1, 2 * (K * K - 1) / a, (1 - K / Q + K * K) / a };
        }
        resetFlag = true;
    }
    void releaseResources() override {}
    void processBlock (AudioBuffer<float>& buf, MidiBuffer&) override {
        ScopedNoDenormals noDenormals;
        if (resetFlag.exchange (false)) {
            integ.clear(); shortHist.clear(); blocks.fill (0); count = pos = 0; acc = 0; top = -99; gain = 1; vu[0] = vu[1] = ll = rr = lr = 0;
            for (int i = 0; i < numValues; ++i) val[(size_t) i] = -70.0f;
            val[gr] = val[lra] = val[corr] = 0.0f; }
        const int n = buf.getNumSamples(); if (n == 0) return;
        auto* L = buf.getWritePointer (0); auto* R = buf.getWritePointer (1);
        if (auto* ph = getPlayHead()) if (auto info = ph->getPosition()) if (auto t = info->getBpm()) bpm = (float) *t;
        // monitoring section: tone, input gain, mute / solo / phase, encoding, output trim
        const float ref = refDb (set[REF]), inG = Decibels::decibelsToGain (set[ING].load()), outG = Decibels::decibelsToGain (set[OUTG].load()), amp = Decibels::decibelsToGain (ref);
        const int tone = (int) set[TONE];
        const bool solo = set[SL] > 0 || set[SR] > 0;
        auto chan = [&] (int m, int so, int ph) { return (set[(size_t) m] > 0 || (solo && set[(size_t) so] == 0)) ? 0.0f : set[(size_t) ph] > 0 ? -1.0f : 1.0f; };
        const float kl = chan (ML, SL, PL), kr = chan (MR, SR, PR);
        for (int i = 0; i < n; ++i) {
            if (tone == 1) { L[i] = R[i] = pink[(size_t) (noise++ % pink.size())] * amp; }
            if (tone == 2) { L[i] = R[i] = (float) std::sin (phase) * amp * 1.41421f; phase = std::fmod (phase + MathConstants<double>::twoPi * 1000 / sr, MathConstants<double>::twoPi); }
            float l = L[i] * inG * kl, r = R[i] * inG * kr;
            if (set[DIFF] > 0) { l = 0.5f * (l - r); r = l; }
            else if (set[MONO] > 0) { l = 0.5f * (l + r); r = l; }
            else if (set[MS] > 0) { const float m = 0.5f * (l + r), d = 0.5f * (l - r); l = m; r = d; }
            L[i] = l * outG; R[i] = r * outG;
        }
        const bool lim = set[LIM] > 0; const float g = Decibels::decibelsToGain (set[DRIVE].load()), ceil = Decibels::decibelsToGain (-1.0f);
        const float rel = 1.0f - (float) std::exp (-1.0 / (sr * 0.08)), vuK = 1.0f - (float) std::exp (-1.0 / (sr * 0.065)),
                    cK = 1.0f - (float) std::exp (-1.0 / (sr * 0.3));
        float low = 1, peak[2] = { 0, 0 };
        for (int i = 0; i < n; ++i) {
            if (lim) {
                float need = jmin (1.0f, ceil / (jmax (std::abs (L[i]), std::abs (R[i])) * g + 1e-9f));
                gain = jmin (need, gain + (1 - gain) * rel); L[i] *= g * gain; R[i] *= g * gain; low = jmin (low, gain);
            }
            float s[2] = { L[i], R[i] };
            for (int c = 0; c < 2; ++c) {
                auto& h = hist[c]; std::move (h.begin() + 1, h.end(), h.begin()); h[11] = s[c];
                peak[c] = jmax (peak[c], std::abs (s[c]));
                for (auto& f : fir) { float v = 0; for (int k = 0; k < 12; ++k) v += f[k] * h[(size_t) k]; peak[c] = jmax (peak[c], std::abs (v)); }
                vu[c] += vuK * (s[c] * s[c] - vu[c]);
                double w = high[c].run (shelf[c].run (s[c])); acc += w * w;
            }
            ll += cK * (s[0] * s[0] - ll); rr += cK * (s[1] * s[1] - rr); lr += cK * (s[0] * s[1] - lr);
            if (++pos >= (int) (sr * 0.1)) {
                blocks[(size_t) (count % 30)] = acc / pos; ++count; acc = 0; pos = 0;
                auto mean = [this] (int m) { m = jmin (m, count); double e = 0; for (int k = 0; k < m; ++k) e += blocks[(size_t) ((count - 1 - k) % 30)]; return e / m; };
                val[lufsM] = lufs (mean (4)); val[lufsS] = lufs (mean (30));
                if (count >= 4) integ.add (mean (4));
                if (count >= 30) shortHist.add (mean (30));
                val[lufsI] = integ.integrated(); val[lra] = shortHist.range();
            }
        }
        for (int c = 0; c < 2; ++c) { float d = toDb ((double) peak[c] * peak[c]); val[(size_t) (tpL + c)] = d; top = jmax (top, d);
            val[(size_t) (vuL + c)] = toDb (vu[c]) - ref; }
        val[maxTp] = top; val[gr] = -Decibels::gainToDecibels (low); val[corr] = (float) (lr / std::sqrt ((double) ll * rr + 1e-20));
        const auto w = fifo.write (jmin (n, fifo.getFreeSpace()));
        int j = 0; w.forEach ([&] (int i) { fl[(size_t) i] = L[j]; fr[(size_t) i] = R[j]; ++j; });
    }
    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "Vahid Analyzer"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
    void getStateInformation (MemoryBlock& m) override { MemoryOutputStream o (m, false); for (auto& v : set) o.writeFloat (v.load()); }
    void setStateInformation (const void* d, int size) override {
        if (size != numSet * 4) return; MemoryInputStream in (d, (size_t) size, false);
        for (int i = 0; i < numSet; ++i) { const float v = in.readFloat(); if (i < SL || i > TONE) set[(size_t) i] = v; } }   // monitor switches always start off
private:
    double sr = 48000, acc = 0; Biquad shelf[2], high[2]; Hist integ, shortHist;
    std::array<double, 30> blocks {}; int count = 0, pos = 0;
    std::array<float, 12> hist[2] {}; float fir[3][12] {};
    std::array<float, 65536> pink {}; size_t noise = 0; double phase = 0;
    float vu[2] {}, ll = 0, rr = 0, lr = 0, gain = 1, top = -99;
};

class Editor : public AudioProcessorEditor, private Timer {
public:
    Editor (Analyzer& a) : AudioProcessorEditor (a), p (a) {
        choice (COL, -1, "Colour", "Pink,Orange,Purple,Blue,Green"); toggle (LIM, -1, "Limiter"); slider (DRIVE, -1, "Drive", 0, 18);
        choice (BARS, 0, "Bars", "2,4,8,16"); choice (RANGE, 0, "Range", "36,48,60");
        choice (AVG, 2, "Average", "Fast,Short,Long"); choice (VIEW, 2, "View", "Curve,Bars"); toggle (GRAB, 2, "Peak labels"); choice (A4, 2, "A4", "440,432");
        choice (MODE, 3, "Mode", "Polar level,Polar dots,Lissajous"); slider (ZOOM, 3, "Zoom", -12, 18); slider (SMOOTH, 3, "Smooth", 0, 100);
        slider (ING, 4, "Input", -18, 18); slider (OUTG, 4, "Trim", -18, 18); choice (REF, 4, "0 VU", "-18,-14,-20");
        toggle (SL, 4, "Solo L"); toggle (ML, 4, "Mute L"); toggle (PL, 4, "Phase L"); toggle (SR, 4, "Solo R"); toggle (MR, 4, "Mute R"); toggle (PR, 4, "Phase R");
        toggle (MONO, 4, "Mono"); toggle (DIFF, 4, "Diff"); toggle (MS, 4, "M/S"); choice (TONE, 4, "Tone", "Off,Pink,Sine");
        for (auto* b : { &assist, &freeze, &reset }) addAndMakeVisible (b);
        assist.onClick = [this] { const float v = 0.5f * (p.val[vuL] + p.val[vuR]); if (v > -39) p.set[ING] = jlimit (-18.0f, 18.0f, p.set[ING] - v); sync(); };
        freeze.setClickingTogglesState (true); reset.onClick = [this] { p.resetFlag = true; past.clear(); };
        for (int i = 0; i < 5; ++i) { addAndMakeVisible (full[i]); full[i].onClick = [this, i] { zoomed = zoomed == i ? -1 : i; resized(); repaint(); }; }
        setResizable (true, true); setResizeLimits (1000, 760, 2400, 1600); setSize (1100, 860); startTimerHz (30);
    }
private:
    struct Control { int id, panel; String name; std::unique_ptr<Component> c; };
    struct Point_ { double t; float peak, loud, red; };
    Analyzer& p; std::vector<Control> controls;
    TextButton assist { "Assist: 0 VU" }, freeze { "Freeze" }, reset { "Reset" }, full[5];
    Rectangle<int> area[5]; Rectangle<float> specPlot; int zoomed = -1;
    dsp::FFT fft { 13 }; dsp::WindowingFunction<float> window { 8192, dsp::WindowingFunction<float>::hann };
    std::array<float, 8192> ml {}, mr {}, sm {}; std::array<float, 16384> fd {};
    std::deque<Point_> past; std::array<float, 61> polar {};
    double now = 0, last = Time::getMillisecondCounterHiRes(); float slowP = 0, slowE = 0, corrS = 0, balS = 0; Point<float> mouse { -1, -1 };

    void choice (int id, int panel, String name, String items) {
        auto b = std::make_unique<ComboBox>(); b->addItemList (StringArray::fromTokens (items, ",", ""), 1); b->setSelectedItemIndex ((int) p.set[(size_t) id], dontSendNotification);
        auto* r = b.get(); r->onChange = [this, r, id] { p.set[(size_t) id] = (float) r->getSelectedItemIndex(); repaint(); };
        addAndMakeVisible (*r); controls.push_back ({ id, panel, name, std::move (b) }); }
    void toggle (int id, int panel, String name) {
        auto b = std::make_unique<TextButton> (name); b->setClickingTogglesState (true); b->setToggleState (p.set[(size_t) id] > 0, dontSendNotification);
        auto* r = b.get(); r->onClick = [this, r, id] { p.set[(size_t) id] = r->getToggleState() ? 1.0f : 0.0f; };
        addAndMakeVisible (*r); controls.push_back ({ id, panel, {}, std::move (b) }); }
    void slider (int id, int panel, String name, double lo, double hi) {
        auto b = std::make_unique<Slider> (Slider::LinearHorizontal, Slider::TextBoxRight); b->setRange (lo, hi, 0.1); b->setTextBoxStyle (Slider::TextBoxRight, false, 44, 20);
        b->setValue (p.set[(size_t) id], dontSendNotification);
        auto* r = b.get(); r->onValueChange = [this, r, id] { p.set[(size_t) id] = (float) r->getValue(); };
        addAndMakeVisible (*r); controls.push_back ({ id, panel, name, std::move (b) }); }
    void sync() { for (auto& k : controls) if (auto* s = dynamic_cast<Slider*> (k.c.get())) s->setValue (p.set[(size_t) k.id], dontSendNotification); }
    Colour accent() const { const float h[] { 338, 24, 268, 212, 155 }; return Colour::fromHSL (h[(int) p.set[COL]] / 360.0f, 0.66f, 0.6f, 1.0f); }

    // places a panel's controls in wrapping rows; returns the height used
    int flow (int panel, Rectangle<int> r, bool apply) {
        int x = 0, y = 0;
        auto put = [&] (Component& c, int w) { if (x + w > r.getWidth() && x > 0) { x = 0; y += 26; } if (apply) { c.setBounds (r.getX() + x, r.getY() + y, w, 22); c.setVisible (true); } x += w + 6; };
        for (auto& k : controls) if (k.panel == panel) {
            if (dynamic_cast<Slider*> (k.c.get())) { x += 40; put (*k.c, 170); }
            else if (dynamic_cast<ComboBox*> (k.c.get())) { x += 52; put (*k.c, k.id == MODE ? 110 : 76); }
            else put (*k.c, 70); }
        if (panel == 4) put (assist, 100);
        return y + 26; }
    void resized() override {
        for (auto& k : controls) k.c->setVisible (false);
        assist.setVisible (false);
        auto r = getLocalBounds().reduced (8);
        auto top = r.removeFromTop (34); reset.setBounds (top.removeFromRight (70).reduced (2, 5)); freeze.setBounds (top.removeFromRight (70).reduced (2, 5));
        top.removeFromLeft (200); flow (-1, top.withTrimmedTop (6), true);
        for (auto& a : area) a = {};
        if (zoomed >= 0) area[zoomed] = r;
        else {
            auto row1 = r.removeFromTop (r.getHeight() * 34 / 100), row2 = r.removeFromTop (r.getHeight() / 2);
            area[0] = row1.removeFromLeft (row1.getWidth() * 66 / 100); area[1] = row1;
            area[2] = row2.removeFromLeft (row2.getWidth() * 60 / 100); area[3] = row2; area[4] = r; }
        for (int i = 0; i < 5; ++i) {
            full[i].setVisible (! area[i].isEmpty()); full[i].setButtonText (zoomed == i ? "X" : "[ ]");
            if (area[i].isEmpty()) continue;
            area[i] = area[i].reduced (3);
            full[i].setBounds (area[i].getRight() - 32, area[i].getY() + 3, 28, 18);
            auto in = area[i].reduced (8, 4); const int h = flow (i, in, false); flow (i, in.removeFromBottom (h), true); }
    }
    void mouseMove (const MouseEvent& e) override { mouse = e.position; repaint(); }
    void mouseExit (const MouseEvent&) override { mouse = { -1, -1 }; }

    void timerCallback() override {
        const double t = Time::getMillisecondCounterHiRes(), dt = jmin (0.1, (t - last) * 0.001); last = t;
        const auto rd = p.fifo.read (p.fifo.getNumReady()); float peak = 0;
        const bool hold = freeze.getToggleState();
        rd.forEach ([&] (int i) { if (hold) return; std::move (ml.begin() + 1, ml.end(), ml.begin()); std::move (mr.begin() + 1, mr.end(), mr.begin());
            ml.back() = p.fl[(size_t) i]; mr.back() = p.fr[(size_t) i]; peak = jmax (peak, std::abs (ml.back()), std::abs (mr.back())); });
        if (hold) return;
        now += dt; past.push_back ({ now, Decibels::gainToDecibels (peak), p.val[lufsS], p.val[gr] });
        while (past.front().t < now - 100) past.pop_front();
        for (size_t i = 0; i < 8192; ++i) fd[i] = 0.5f * (ml[i] + mr[i]);
        std::fill (fd.begin() + 8192, fd.end(), 0.0f); window.multiplyWithWindowingTable (fd.data(), 8192); fft.performFrequencyOnlyForwardTransform (fd.data());
        const float tc[] { 0.06f, 0.3f, 1.5f }, k = 1 - std::exp (-(float) dt / tc[(int) p.set[AVG]]);
        for (size_t i = 0; i < 8192; ++i) sm[i] += k * (jmax (-120.0f, Decibels::gainToDecibels (fd[i] / 2048.0f, -120.0f)) - sm[i]);
        float e = 0; for (size_t i = 6000; i < 8192; ++i) e += 0.5f * (ml[i] * ml[i] + mr[i] * mr[i]) / 2192.0f;
        slowP = jmax (peak * peak, slowP * std::exp (-(float) dt / 1.5f)); slowE += (e - slowE) * (float) dt;
        repaint();
    }
    static String hz (double f) { return f < 1000 ? String (f, f < 100 ? 1 : 0) + " Hz" : String (f / 1000, 2) + " kHz"; }
    String note (double f) const {
        const double q = 69 + 12 * std::log2 (f / (p.set[A4] > 0 ? 432.0 : 440.0)); const int m = roundToInt (q);
        return MidiMessage::getMidiNoteName (m, true, true, 4) + " " + String (roundToInt ((q - m) * 100)) + "c"; }
    static void txt (Graphics& g, const String& s, float x, float y, float w = 140, Justification j = Justification::centredLeft) { g.drawText (s, Rectangle<float> (x, y, w, 14), j); }
    void meterBar (Graphics& g, Rectangle<float> r, float f, Colour c, bool down) { g.setColour (Colour (0xff202026)); g.fillRect (r); g.setColour (c);
        const float len = r.getHeight() * jlimit (0.0f, 1.0f, f); g.fillRect (down ? r.withHeight (len) : r.withTop (r.getBottom() - len)); }

    void paint (Graphics& g) override {
        const auto acc = accent(); g.fillAll (Colour (0xff242428));
        g.setColour (acc); g.setFont (FontOptions (22.0f, Font::bold)); g.drawText ("Vahid Analyzer", 12, 8, 200, 30, Justification::left);
        g.setFont (FontOptions (11.0f));
        const char* titles[] { "Level history", "All-in-one meter", "Spectrum", "Stereo field", "VU meter" };
        for (int i = 0; i < 5; ++i) {
            if (area[i].isEmpty()) continue;
            g.setColour (Colour (0xff111114)); g.fillRoundedRectangle (area[i].toFloat(), 8);
            auto in = area[i].reduced (8, 4); g.setColour (Colours::grey); g.drawText (titles[i], in.removeFromTop (18), Justification::left);
            in.removeFromBottom (flow (i, in, false) + 4);
            for (auto& k : controls) if (k.panel == i && k.name.isNotEmpty()) { g.setColour (Colours::grey); g.drawText (k.name, k.c->getX() - 54, k.c->getY(), 50, 22, Justification::right); }
            Graphics::ScopedSaveState save (g); g.reduceClipRegion (in);
            auto r = in.toFloat();
            if (i == 0) history (g, r, acc); else if (i == 1) meters (g, r, acc); else if (i == 2) spectrum (g, r, acc); else if (i == 3) field (g, r, acc); else vuMeter (g, r, acc);
        }
        for (auto& k : controls) if (k.panel == -1 && k.name.isNotEmpty()) { g.setColour (Colours::grey); g.drawText (k.name, k.c->getX() - 44, k.c->getY(), 40, 22, Justification::right); }
    }
    void history (Graphics& g, Rectangle<float> r, Colour acc) {
        const int bars[] { 2, 4, 8, 16 }, ranges[] { 36, 48, 60 }; const int nb = bars[(int) p.set[BARS]]; const float range = (float) ranges[(int) p.set[RANGE]];
        const double dur = nb * 240.0 / jmax (20.0f, p.bpm.load());
        for (int i = 0; i <= nb * 4; ++i) { g.setColour (Colour (i % 4 ? 0xff1d1d22 : 0xff3a3a44)); g.drawVerticalLine ((int) (r.getRight() - r.getWidth() * i / (nb * 4)), r.getY(), r.getBottom()); }
        for (int k = 0; k < 3; ++k) {
            Path path; bool started = false; float first = 0;
            for (auto& q : past) { if (q.t < now - dur - 0.1) continue;
                const float x = r.getRight() - (float) ((now - q.t) / dur) * r.getWidth(), v = k == 0 ? q.peak : k == 1 ? q.loud : -q.red;
                const float y = r.getY() + jlimit (0.0f, 1.0f, -v / range) * r.getHeight();
                if (! started) { path.startNewSubPath (x, y); first = x; started = true; } else path.lineTo (x, y); }
            if (k == 0 && started) { auto fill = path; fill.lineTo (r.getRight(), r.getBottom()); fill.lineTo (first, r.getBottom()); g.setColour (acc.withAlpha (0.5f)); g.fillPath (fill); }
            g.setColour (k == 0 ? acc.brighter() : k == 1 ? Colour (0xffffd98a) : Colour (0xffff5d5d)); g.strokePath (path, PathStrokeType (1.2f)); }
        g.setColour (Colours::grey); txt (g, String (p.bpm.load(), 1) + " BPM", r.getX(), r.getY());
    }
    void meters (Graphics& g, Rectangle<float> r, Colour acc) {
        const int ids[] { tpL, tpR, lufsM, lufsS, lufsI, gr }; const char* names[] { "TP L", "TP R", "M", "S", "I", "GR" };
        const float cw = r.getWidth() / 6; auto foot = r.removeFromBottom (18);
        for (int i = 0; i < 6; ++i) {
            const float v = p.val[(size_t) ids[i]]; const float x = r.getX() + i * cw;
            Rectangle<float> bar (x + cw * 0.3f, r.getY(), cw * 0.4f, r.getHeight() - 30);
            meterBar (g, bar, i == 5 ? v / 18 : (v + 48) / (i < 2 ? 51.0f : 48.0f), i == 5 ? Colour (0xffff5d5d) : (i < 2 && v > -1) ? Colours::orange : acc, i == 5);
            g.setColour (Colours::white); txt (g, String (v, 1), x, bar.getBottom() + 2, cw, Justification::centred); txt (g, names[i], x, bar.getBottom() + 15, cw, Justification::centred); }
        const float mt = p.val[maxTp], li = p.val[lufsI];
        txt (g, "Max TP " + String (mt, 1) + "   LRA " + String (p.val[lra].load(), 1) + "   PLR " + String (li > -70 ? mt - li : 0.0f, 1), foot.getX(), foot.getY(), foot.getWidth(), Justification::centred);
    }
    void spectrum (Graphics& g, Rectangle<float> r, Colour acc) {
        auto foot = r.removeFromBottom (16); specPlot = r;
        const double bw = jmax (8000.0, p.getSampleRate()) / 8192;
        auto freq = [&] (float x) { return 20.0 * std::pow (1000.0, (x - r.getX()) / r.getWidth()); };
        auto Y = [&] (float db) { return r.getY() + jlimit (0.0f, 1.0f, -db / 96) * r.getHeight(); };
        auto level = [&] (double f) { const double b = f / bw; const int i = jlimit (0, 4094, (int) b); return sm[(size_t) i] + (float) jlimit (0.0, 1.0, b - i) * (sm[(size_t) i + 1] - sm[(size_t) i]); };
        for (int f : { 50, 100, 200, 500, 1000, 2000, 5000, 10000 }) { const float x = r.getX() + r.getWidth() * (float) (std::log (f / 20.0) / std::log (1000.0));
            g.setColour (Colour (0xff232328)); g.drawVerticalLine ((int) x, r.getY(), r.getBottom()); g.setColour (Colours::grey); txt (g, String (f), x + 2, r.getBottom() - 14); }
        const bool isBars = p.set[VIEW] > 0; const float step = isBars ? 8.0f : 2.0f;
        std::vector<Point<float>> pts; Path path; path.startNewSubPath (r.getBottomLeft());
        for (float x = r.getX(); x < r.getRight(); x += step) {
            float v = level (freq (x));
            for (int i = (int) (freq (x) / bw) + 1; i <= jmin (4095, (int) (freq (x + step) / bw)); ++i) v = jmax (v, sm[(size_t) i]);
            pts.push_back ({ x, v }); path.lineTo (x, Y (v));
            if (isBars) { g.setColour (acc); g.fillRect (x, Y (v), step - 2, r.getBottom() - Y (v)); } }
        if (! isBars) { auto fill = path; fill.lineTo (r.getBottomRight()); g.setColour (acc.withAlpha (0.3f)); g.fillPath (fill); g.setColour (acc); g.strokePath (path, PathStrokeType (1.2f)); }
        if (p.set[GRAB] > 0) {
            std::vector<Point<float>> peaks, shown;
            for (size_t i = 3; i + 3 < pts.size(); ++i) { bool top = pts[i].y > -80; for (size_t j = i - 3; j <= i + 3; ++j) top = top && pts[j].y <= pts[i].y; if (top) peaks.push_back (pts[i]); }
            std::sort (peaks.begin(), peaks.end(), [] (auto& a, auto& b) { return a.y > b.y; });
            for (auto& q : peaks) { if (shown.size() >= 5) break; if (std::any_of (shown.begin(), shown.end(), [&] (auto& s) { return std::abs (s.x - q.x) < 70; })) continue;
                shown.push_back (q); const float y = Y (q.y); Rectangle<float> tag (jlimit (r.getX(), r.getRight() - 68, q.x - 34), jmax (r.getY(), y - 26), 68, 16);
                g.setColour (acc.brighter (0.6f)); g.fillRoundedRectangle (tag, 4); g.fillEllipse (q.x - 3, y - 3, 6, 6); g.setColour (Colours::black); g.drawText (hz (freq (q.x)), tag, Justification::centred); }
            for (size_t i = pts.size(); i-- > 0;) if (pts[i].y > -78) { g.setColour (Colours::white); txt (g, "Top " + hz (freq (pts[i].x)), jmin (pts[i].x, r.getRight() - 90), Y (pts[i].y) - 18); break; } }
        auto power = [&] (double a, double b) { double e = 0; for (int i = (int) std::ceil (a / bw); i < b / bw && i < 4096; ++i) e += std::pow (10.0, sm[(size_t) i] / 10.0); return e / std::log2 (b / a); };
        const double all = power (20, 20000); double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int o = 0; o < 9; ++o) { const double v = toDb (power (31.0 * (1 << o), 62.0 * (1 << o))); sx += o; sy += v; sxx += o * o; sxy += o * v; }
        auto d = [&] (double a, double b) { return String (toDb (power (a, b) / (all + 1e-20)), 1); };
        g.setColour (acc.brighter()); txt (g, all > 1e-11 ? "Vs pink: lows " + d (20, 200) + "  mids " + d (200, 2000) + "  highs " + d (2000, 20000) + " dB   tilt " + String ((9 * sxy - sx * sy) / (9 * sxx - sx * sx), 1) + " dB/oct" : String ("Vs pink: no signal"), foot.getX(), foot.getY(), foot.getWidth());
        if (r.contains (mouse)) { const double f = freq (mouse.x); g.setColour (Colours::white.withAlpha (0.5f)); g.drawVerticalLine ((int) mouse.x, r.getY(), r.getBottom());
            Rectangle<float> tip (jmin (mouse.x + 8, r.getRight() - 190), r.getY() + 2, 190, 18); g.setColour (acc.brighter (0.6f)); g.fillRoundedRectangle (tip, 4);
            g.setColour (Colours::black); g.drawText (hz (f) + "  " + note (f) + "  " + String (level (f), 1) + " dB", tip, Justification::centred); }
    }
    void field (Graphics& g, Rectangle<float> r, Colour acc) {
        auto foot = r.removeFromBottom (30); const int mode = (int) p.set[MODE]; const bool liss = mode == 2;
        const float cx = r.getCentreX(), cy = liss ? r.getCentreY() : r.getBottom() - 4, rad = liss ? r.getHeight() / 2 - 14 : jmin (r.getWidth() / 2 - 14, r.getHeight() - 20);
        const float zoom = Decibels::decibelsToGain (p.set[ZOOM].load()), sm01 = p.set[SMOOTH] / 100.0f, k = 1 - std::exp (-33.0f / (30 + sm01 * sm01 * 900));
        g.setColour (Colour (0xff44444c));
        for (float a : { -0.785f, 0.0f, 0.785f }) g.drawLine (cx, cy, cx + std::sin (a) * rad, cy - std::cos (a) * rad);
        g.drawText ("L", (int) (cx - rad * 0.75f) - 14, (int) (cy - rad * 0.75f) - 14, 14, 14, Justification::centred); g.drawText ("R", (int) (cx + rad * 0.75f), (int) (cy - rad * 0.75f) - 14, 14, 14, Justification::centred);
        std::array<float, 61> bins {}; g.setColour (acc.withAlpha (0.35f + 0.4f * (1 - sm01)));
        const size_t len = 2048 + (size_t) (sm01 * 6000);
        for (size_t i = 8192 - len; i < 8192; i += (liss || mode == 1) ? 3 : 1) {
            const float s = (mr[i] - ml[i]) * 0.707f * zoom, m = (ml[i] + mr[i]) * 0.707f * zoom;
            if (liss) { g.fillRect (cx + jlimit (-1.0f, 1.0f, s) * rad, cy - jlimit (-1.0f, 1.0f, m) * rad, 1.5f, 1.5f); continue; }
            const float a = std::atan2 (m < 0 ? -s : s, std::abs (m)), d = jlimit (0.0f, 1.0f, 1 + toDb (s * s + m * m) / 48);
            if (mode == 1) { if (d > 0) g.fillRect (cx + std::sin (a) * d * rad, cy - std::cos (a) * d * rad, 1.5f, 1.5f); }
            else { auto& b = bins[(size_t) jlimit (0, 60, roundToInt ((a / MathConstants<float>::pi + 0.5f) * 60))]; b = jmax (b, d); } }
        if (mode == 0) { Path shape; shape.startNewSubPath (cx, cy);
            for (size_t j = 0; j < 61; ++j) polar[j] += (bins[j] - polar[j]) * (bins[j] > polar[j] ? k : k * 0.4f);
            for (size_t j = 0; j < 61; ++j) { const float a = (j / 60.0f - 0.5f) * MathConstants<float>::pi, d = rad * (2 * polar[j] + polar[j ? j - 1 : 0] + polar[jmin ((size_t) 60, j + 1)]) / 4; shape.lineTo (cx + std::sin (a) * d, cy - std::cos (a) * d); }
            shape.closeSubPath(); g.fillPath (shape); g.setColour (acc.brighter()); g.strokePath (shape, PathStrokeType (1.2f)); }
        float l = 0, rr = 0; for (size_t i = 4096; i < 8192; ++i) { l += ml[i] * ml[i]; rr += mr[i] * mr[i]; }
        corrS += (p.val[corr] - corrS) * k; balS += ((std::sqrt (rr) - std::sqrt (l)) / (std::sqrt (rr) + std::sqrt (l) + 1e-9f) - balS) * k;
        for (int i = 0; i < 2; ++i) { const float v = i ? balS : corrS, y = foot.getY() + 4 + i * 14, x0 = foot.getX() + 70, w = foot.getWidth() - 115;
            g.setColour (Colours::grey); txt (g, i ? "Balance" : "Correlation", foot.getX(), y - 3); g.drawHorizontalLine ((int) y + 4, x0, x0 + w);
            g.setColour (! i && v < 0 ? Colours::red : acc); g.fillRect (x0 + (v + 1) / 2 * w - 3, y, 6.0f, 9.0f); g.setColour (Colours::white); txt (g, String (v, 2), x0 + w + 8, y - 3); }
    }
    void vuMeter (Graphics& g, Rectangle<float> r, Colour acc) {
        auto side = r.removeFromRight (r.getWidth() * 0.3f);
        for (int c = 0; c < 2; ++c) {
            auto m = r.withWidth (r.getWidth() / 2 - 4).translated (c * r.getWidth() / 2, 0);
            g.setColour (Colour (0xff1c1c21)); g.fillRoundedRectangle (m, 6);
            const float rad = jmin (m.getHeight() * 0.65f, m.getWidth() * 0.5f), ox = m.getCentreX(), oy = m.getBottom() - 8;
            auto at = [&] (float db, float d) { const float a = (-140 + 100 * std::pow (10.0f, (jlimit (-40.0f, 3.0f, db) - 3) / 40)) * MathConstants<float>::pi / 180; return Point<float> (ox + std::cos (a) * d, oy + std::sin (a) * d); };
            for (int db : { -20, -10, -7, -5, -3, 0, 3 }) { g.setColour (db >= 0 ? acc : Colours::grey); g.drawLine ({ at ((float) db, rad), at ((float) db, rad + 7) });
                const auto q = at ((float) db, rad + 17); txt (g, String (db), q.x - 12, q.y - 7, 24, Justification::centred); }
            const float v = p.val[(size_t) (vuL + c)];
            g.setColour (Colours::white); g.drawLine ({ Point<float> (ox, oy), at (v, rad + 4) }, 2);
            txt (g, String (c ? "R  " : "L  ") + String (jmax (-40.0f, v), 1) + " VU", m.getX() + 6, m.getBottom() - 16); }
        const float crest = slowE > 1e-8f ? jmax (0.0f, toDb (slowP) - toDb (slowE)) : 0, av = 0.5f * (p.val[vuL] + p.val[vuR]);
        side.removeFromLeft (12);
        for (int i = 0; i < 2; ++i) { const float f = i ? crest / 24 : crest > 0 ? jlimit (0.0f, 1.0f, 1 - (crest - 3) / 21) : 0, y = side.getY() + 8 + i * 24;
            g.setColour (Colours::grey); txt (g, i ? "Crest" : "Density", side.getX(), y); g.setColour (Colour (0xff202026)); g.fillRect (side.getX() + 55, y + 2, side.getWidth() - 115, 10.0f);
            g.setColour (acc); g.fillRect (side.getX() + 55, y + 2, (side.getWidth() - 115) * jmin (1.0f, f), 10.0f); g.setColour (Colours::white); txt (g, i ? String (crest, 1) + " dB" : String (roundToInt (f * 100)) + " %", side.getRight() - 54, y, 54); }
        g.setColour (acc.brighter()); g.setFont (FontOptions (15.0f, Font::bold));
        txt (g, av > -39 ? "Trim to 0 VU: " + String (-av, 1) + " dB" : String ("No signal"), side.getX(), side.getY() + 62, side.getWidth()); g.setFont (FontOptions (11.0f));
    }
};
AudioProcessorEditor* Analyzer::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Analyzer(); }
