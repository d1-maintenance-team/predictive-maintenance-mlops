# ARGUS-X — cinematic shot pack (run in Codex with the Higgsfield MCP, unlimited allowance)

Goal: a movie-trailer scroll story. Scrolling plays one continuous camera move:
airliner in the sky → push into the left engine → through the fan → HPC cutaway (the FD001 fault).
The frontend scrubs these clips with GSAP ScrollTrigger; live RUL data is an HTML layer on top.

## Rules for every generation
- Use the **unlimited allowance** (`use_unlim: true`). If a request is refused as not covered, stop and report; do not spend credits.
- Photoreal, cinematic, 16:9, **no audio** (`generate_audio: false`), 1080p.
- Fictional livery only: ivory fuselage, deep navy tail, thin coral-red cheatline. **No airline names, no Airbus/Boeing logos, no text, no registration.**
- Colour grade to the site palette: warm peach / rose light (#FFE3D6, #FFC6B8), ivory highlights (#FFF7F2), navy shadows (#2F4A72), coral-red accents only on the HPC (#E3515B).
- Camera moves are slow and smooth (no cuts inside a clip), so scroll-scrubbing looks fluid.

## Step 1 — keyframe stills (image model `auto`, 2k, quality high, 16:9)
Generate these first and approve them; they anchor the videos.

**K1 — hero airliner**
> Cinematic movie-trailer still, photorealistic. A modern twin-engine narrow-body airliner (A320-family proportions: rounded nose, four-pane cockpit windscreen, single row of cabin windows, swept wings with upturned sharklets, two large high-bypass turbofan engines under the wings) flying above a sea of soft clouds at golden hour. Three-quarter front view from slightly below and to the left, the left engine prominent in the lower third. Plain fictional livery: warm ivory fuselage, deep navy blue tail fin, a thin coral-red cheatline. No airline name, no logos, no text, no registration. Warm peach and soft rose sunlight, pale lavender-blue haze toward the bottom, subtle lens flare, anamorphic cinema look, realistic metal and paint reflections, sharp focus on the aircraft.

**K2 — engine close-up** (reference: K1 as `image_references`)
> Same aircraft and lighting as the reference. Tight cinematic close-up of the left under-wing high-bypass turbofan engine and its pylon, seen from the front-left, nacelle lip and fan spinner clearly visible, wing underside above. Golden-hour rim light on the nacelle, peach and rose tones, clouds softly out of focus behind. No logos or text.

**K3 — fan face**
> Extreme close-up, straight into the front of a high-bypass turbofan: wide titanium fan blades in a ring, the spiral-marked spinner at the centre, filling the frame. Warm golden light grazing the blade edges, deep navy shadows inside. Photorealistic, cinematic, shallow depth of field. No logos or text.

**K4 — HPC cutaway**
> Photorealistic cinematic cutaway of a turbofan engine core, side view, casing cut open: the high-pressure compressor with nine rows of small tightly packed blades, tapering toward the combustor. One HPC stage glows a soft coral red (#E3515B) as if under inspection; the rest is clean titanium and navy shadow. Warm ivory and peach studio-like light, dark gradient background, engineering precision, no labels, no text.

**K5 — end card**
> Same airliner as K1 flying away into a vast peach and rose sunset sky, small in frame, long contrail, calm and hopeful, lots of negative space at the top for a title. No logos or text.

## Step 2 — video shots (video model `auto` = Seedance 2.5, mode `omni_reference`, 6–8 s, 1080p, 16:9, no audio)
Chain them: each shot's **end_image** is the next keyframe, so the scroll feels like one camera move.

| Shot | start_image | end_image | Camera prompt |
|---|---|---|---|
| S1 hero | K1 | — | Slow orbit to the right around the airliner, slight push-in, clouds drifting below, gentle sun flare. |
| S2 approach | K1 | K2 | Smooth continuous dolly from the wide hero view toward the left engine, ending framed on the nacelle. |
| S3 into the engine | K2 | K3 | Camera glides into the engine intake, the fan blades growing to fill the frame, fan slowly turning. |
| S4 the core | K3 | K4 | Camera passes through the spinning fan into the engine core; the casing peels away to reveal the HPC cutaway with the red-glowing stage. |
| S5 finale | K4 | K5 | Pull back out of the engine and away from the aircraft, revealing it flying into the sunset. |

## Step 3 — deliver
Download every approved file into `C:\IoT-Cloud-project\predictive-maintenance-mlops\frontend\public\cinema\`
with these names: `k1_hero.png … k5_end.png`, `s1_hero.mp4 … s5_finale.mp4`.
Write the Higgsfield job ids and prompts into `frontend/public/cinema/SOURCES.md`.
Do not edit any other file in the repo.
