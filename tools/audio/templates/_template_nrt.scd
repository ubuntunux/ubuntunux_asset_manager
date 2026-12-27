// ============================================================================
// ubuntunux-engine - Canonical Headless SuperCollider NRT Starter Template
// Pipeline contract (`ADR-013`):
//   - Declare ALL `var` statements at the top of each `(...)` / function block.
//   - Read output path from `SC_OUT_WAV` (32-bit float WAV, dry/semi-dry).
//   - Read optional tuning parameters from `SC_PARAMS_JSON` via parseYAML.
//   - Always pass unique `oscFilePath: outPath ++ ".osc"` and delete it in `action:`.
//   - Let `tools/audio/sc_pipeline.py` handle critique, polish, Rust cook-audio,
//     LUFS mastering, OGG export, and final verification.
// ============================================================================
(
var outPath, paramsPath, rawParams, params;
var sampleRate, numChannels, durationSec, xfadeSec, totalSec;
var gain, cutoffHz, seed;
var synthDef, score, options;

outPath = "SC_OUT_WAV".getenv ? "/tmp/ubx_sc_template_raw.wav";
paramsPath = "SC_PARAMS_JSON".getenv;

sampleRate = 44100;
numChannels = 2;
durationSec = 4.0;
xfadeSec = 0.0;
gain = 0.25;
cutoffHz = 1800.0;
seed = 1001;

if(paramsPath.notNil and: { File.exists(paramsPath) }) {
    rawParams = File.readAllString(paramsPath);
    params = rawParams.parseYAML;
    if(params["sample_rate"].notNil) { sampleRate = params["sample_rate"].asInteger; };
    if(params["channels"].notNil) { numChannels = params["channels"].asInteger; };
    if(params["duration_sec"].notNil) { durationSec = params["duration_sec"].asFloat; };
    if(params["xfade_sec"].notNil) { xfadeSec = params["xfade_sec"].asFloat; };
    if(params["gain"].notNil) { gain = params["gain"].asFloat; };
    if(params["cutoff_hz"].notNil) { cutoffHz = params["cutoff_hz"].asFloat; };
    if(params["seed"].notNil) { seed = params["seed"].asInteger; };
};

totalSec = durationSec + xfadeSec;

synthDef = SynthDef(\ubxTemplateNrt, { |out=0, g=0.25, cutoff=1800, s=1001|
    var driftL, driftR, sigL, sigR;
    RandSeed.ir(1, s);

    driftL = LFNoise2.kr(0.45).range(0.65, 1.25);
    driftR = LFNoise2.kr(0.41).range(0.65, 1.25);

    sigL = LPF.ar(HPF.ar(PinkNoise.ar(g), 55), cutoff) * driftL;
    sigR = LPF.ar(HPF.ar(PinkNoise.ar(g), 55), cutoff) * driftR;

    Out.ar(out, LeakDC.ar(if(numChannels == 1, [sigL], [sigL, sigR])));
});

score = Score([
    [0.0, [\d_recv, synthDef.asBytes]],
    [0.0, [\s_new, \ubxTemplateNrt, 1000, 0, 0, \g, gain, \cutoff, cutoffHz, \s, seed]],
    [totalSec, [\c_set, 0, 0]]
]);

options = ServerOptions.new
    .numOutputBusChannels_(numChannels)
    .sampleRate_(sampleRate);

score.recordNRT(
    oscFilePath: outPath ++ ".osc",
    outputFilePath: outPath,
    headerFormat: "WAV",
    sampleFormat: "float",
    options: options,
    duration: totalSec,
    action: {
        if(File.exists(outPath ++ ".osc")) { File.delete(outPath ++ ".osc"); };
        ("Rendered NRT float WAV: " ++ outPath).postln;
        0.exit;
    }
);
)
