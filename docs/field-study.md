# One hundred subjects, one question per edge

Can the agent tell what to keep, what to exclude and when to switch methods? We tested **99 photographs and one 337-frame video**. The photographs exercise spatial coverage. Only the movie tests a continuous action in this set.

The [historical Pexels collection on Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Files_from_Pexels) provided 100 distinct source files with reviewed CC0 records and Pexels credits. The table links each Commons record, including author and license details. The checks used local copies, including resized photographs and a 768 × 432 video proxy. No current Pexels API collection, training, model tuning or rehosting is needed. The [current Pexels terms](https://help.pexels.com/hc/en-us/articles/900005880463-What-are-the-Terms-and-Conditions) differ from these historical CC0 releases.

## What changed in the app

- The [planning guide](../skills/rotoisfun/references/shot-planning.md#choosing-a-method-after-the-100-file-study) separates fur and fine structures from whole-person hair. It distinguishes atmospheric density, emission, shadow and reflection. The latter four preserve input coverage by default. Some need a separate source pass or a clean reference to solve physically.
- Native `sample_key` estimates local coverage along a two-color ramp. A localized dark key inside the cyclist selection opened the wheels. On the beard test, a bright key recovered fine detail but cut holes into the face. Keep it confined to the edge.
- [Anchors](matte-qc.md#test-the-requested-subject) check actual foreground and excluded regions. Probe every important instance independently. A passing test at the center of the group missed people on both sides.
- [Managed image sequences](color.md) use OpenImageIO and OpenColorIO before working RGB is bounded. Geometry and linear alpha travel separately. The color tests used synthetic float EXRs with known values. The JPEGs and WebM cannot validate camera color or HDR.

## What ran

Each photograph went through MCP assessment, visual review, a saved target plan, prompted SAM 2.1 Hiera-Tiny, a trimap and ViTMatte Small. Local workers reused model weights between independent images. We reviewed the resulting overlays and tried alternative prompts on 12 images. Some needed a different construction altogether. The material column records the recommended route after review. It does not imply a separate model was trained, run or validated for each material. The split notes describe the next production steps. The test delivered one selected target per file.

**Coverage tests.** 173 of 176 point checks met their specified bounds. Most points came from prompts, so this measures adherence to those instructions. Three test points needed inspection. The stethoscope probe landed on a fractional boundary, the seedling point fell between leaves, and the wheel point landed beside the hub. We kept the three original mismatches in the count. Six new interior and background checks across these three images passed. These tests do not score complete contours. There is no reference alpha.

**Interchange.** The app rendered and verified 436 PNG16 files and 436 full-float EXRs across the photos and movie. An independent OpenImageIO read checked 171,889,382 pixel locations. Each EXR contained matching premultiplied white RGBA and a named coverage plane. The largest EXR versus PNG16 difference after rounding was one 16-bit code. The scene-linear test independently exercised CLI and MCP with ACES 1.3, 2.0 and 2.1. Full data and display origins of (−20, 7), pixel aspect 1.2 and alpha 0.375 survived. The maximum display error was under 0.5 of an 8-bit code against the reference OCIO processor.

## Three failures worth keeping

1. **The engine behind the propeller.** A tighter prompt helped, yet left fragments. Four editable shapes for the hub and blades excluded the engine. A native similarity track is a good starting test for a moving rigid object with linked holes.
2. **Seven people against a wall.** A single prompt selected only some members. Independent selections, combined as a union before a shared trimap pass, preserved all seven sampled interiors. Keep the instances on separate channels when the brief calls for individual mattes.
3. **A lion shrinking into dry grass.** All 29 assessment sheets were reviewed. We used 57 independently prompted crops, bidirectional DIS flow, signed-distance interpolation, a lower-body key, an animated tail and a holdout for an overlapping animal. A strong pass removed raw temporal flags but left ten dense pulses. A shot-specific OpenCV correction varied the balance of plate motion and symmetric alignment between walking and turning. This additional work is outside the built-in conservative solver. The final MCP check found zero raw flags, suspected jitter, uncertain reversals or dense pulses across 335 windows. Two small regions near the feet remain disconnected at frames 1132–1133. The distant mane is limited by proxy detail. Editable and soft versions had a median 96.6% intersection over union at half coverage, a measure of agreement between versions.

## A separate motion check

Six local ten-frame SDR samples from three films and three TV productions tested different problems. All frames were assessed and reviewed. Four excerpts passed guarded delivery. Two remained on hold, a fast pan and a vehicle reveal. No titles, frames or project paths are included here.

- On a small rigid prop, a similarity track with two subtractive openings reduced high-confidence deviations from 2,323 to 205 compared with the tracked selector. Five pulse frames still needed review.
- In low light, a smooth matte spilled into the letterbox bars. Intersect the actual active picture last and test known black regions. Confirm the aperture visually first.
- In the pan, reducing a recurrent estimate's weight at a shoulder restored the test point from 0.381 to 1.0 while keeping the open arm gap at zero. High deviations rose from 1,478 to 1,744. Fidelity and motion consistency need separate checks.
- During the vehicle reveal, holdouts reduced high deviations from 811 to 689. Seven uncertain reversals remained. Check the tires and changing occlusion before delivery.

## Case index

Each source number links to its reviewed record. The selected version identifies the preferred local candidate. Glass and glow silhouettes only establish an aperture or region of interest. Rigging, smoke, crowds, overlapping glass, motion-blurred propellers and distant fur still need detailed edge work before use in a final composite.

| File | Target | Material | Selected version | What to keep separate or check next |
| --- | --- | --- | --- | --- |
| [001](https://commons.wikimedia.org/wiki/File:1964_Lotus-Climax_25.jpg) | Lotus and driver | rigid | First pass | Split tyres, helmet and chassis. Preserve the spinning edge and exclude the road shadow. |
| [002](https://commons.wikimedia.org/wiki/File:2_Persons_Holding_Their_Hands.jpeg) | Red sleeve | deforming | First pass | Stop at the cuff and separate fingers and wrist where the hands meet. |
| [003](https://commons.wikimedia.org/wiki/File:2iphone.jpg) | Phone | rigid | Re-prompted | Preserve the cropped corner and camera island. Exclude the contact shadow. |
| [004](https://commons.wikimedia.org/wiki/File:4x4_restos.jpg) | Desert sky | sky | First pass | Follow the undulating horizon. Protect distant peaks in the amber haze. |
| [005](https://commons.wikimedia.org/wiki/File:A_woman_involved_in_daydreaming.jpg) | Straw hat | rigid | First pass | Keep the ribbon with the crown. Separate flyaways from the curved brim. |
| [006](https://commons.wikimedia.org/wiki/File:A.M._in_front_of_the_Hungarian_Parliament.jpg) | Man and backpack | hair | First pass | Split the pack and jacket. Check hair and straps against the detailed facade. |
| [007](https://commons.wikimedia.org/wiki/File:Adventure-Alpine-Altitude-Climb-279473.JPG) | Sky above peaks | sky | Re-prompted | Separate snow from cloud at the saddle. Use a holdout along weak ridges. |
| [008](https://commons.wikimedia.org/wiki/File:Adventure-beach-compass-691637.jpg) | Open compass | rigid | First pass | Split the lid and dial. Hold out overlapping fingertips and preserve the loop. |
| [009](https://commons.wikimedia.org/wiki/File:Adventure-clouds-environment-672358.jpg) | Hiker | deforming | First pass | Separate the pack and legs. Preserve gaps against textured grass. |
| [010](https://commons.wikimedia.org/wiki/File:Agriculture-environment-flower-33044.jpg) | Sunflower head | deforming | First pass | Keep individual petal tips. Exclude the stem and the flower at frame right. |
| [011](https://commons.wikimedia.org/wiki/File:Airlander-144002.jpeg) | Airship | rigid | First pass | Separate the tail surfaces, gondola and mooring hardware against soft cloud. |
| [012](https://commons.wikimedia.org/wiki/File:Alarm-clock-art-background-1037993.jpg) | Alarm clock | rigid | First pass | Protect narrow feet, bells and the handle opening against the split wall. |
| [013](https://commons.wikimedia.org/wiki/File:Angrey_bearded_man.jpg) | Man in beanie | hair | First pass | Separate hat, face, beard and shirt. Protect dark beard contours and both ears. |
| [014](https://commons.wikimedia.org/wiki/File:AOC_verres_vin_ros%C3%A9.jpg) | Right wine glass envelope | glass | First pass | Treat rim, stem and liquid separately. An aperture cannot determine transmission. |
| [015](https://commons.wikimedia.org/wiki/File:Apple15112024.jpg) | Apple | rigid | First pass | Include the narrow stalk. Stop above the soft contact shadow. |
| [016](https://commons.wikimedia.org/wiki/File:Artistic-asphalt-automobiles-799443.jpg) | Handheld phone | rigid | First pass | Separate reflected road from bezel. Cut the holding fingers out of the side edges. |
| [017](https://commons.wikimedia.org/wiki/File:Ashok_Chakra.jpg) | Carved wheel | rigid | First pass | Check relief against the backing stone. Retain the negative spaces between spokes where visible. |
| [018](https://commons.wikimedia.org/wiki/File:Aurora_Borealis_over_Kirkenes,_Norway.jpg) | Aurora sky | sky | Re-prompted | Protect silhouettes, roofline and branches. Separate luminous windows from sky. |
| [019](https://commons.wikimedia.org/wiki/File:Ball_Near_Golf_Hole.jpg) | Golf ball | rigid | First pass | Fit the circular edge above the cup. Exclude near grass and grounding shadow. |
| [020](https://commons.wikimedia.org/wiki/File:Baloji_-_Les_Ardentes_2016.jpg) | Singer | hair | First pass | Separate the hat and jacket. Hold out the microphone and watch backlight spill. |
| [021](https://commons.wikimedia.org/wiki/File:Beard-eyewear-htc-vive-373905.jpg) | VR headset | rigid | First pass | Isolate the shell and strap. Hold out the ear and facial hair. |
| [022](https://commons.wikimedia.org/wiki/File:Blonde_textured_hair_black_top.jpg) | Woman by window | hair | First pass | Refine the flyaways at the bright window separately from the dark dress. |
| [023](https://commons.wikimedia.org/wiki/File:Blue_sunset_with_shoreline_under_clouds.jpg) | Seascape sky | sky | First pass | Follow the ocean horizon. Exclude distant headlands and keep the cloud layers. |
| [024](https://commons.wikimedia.org/wiki/File:Blur-board-close-up-1018483.jpg) | Skateboard | rigid | First pass | Split deck, truck and wheels. Hold out both shoes and the contact shadow. |
| [025](https://commons.wikimedia.org/wiki/File:Blur-cars-dew-125510.jpg) | Pale car behind wet glass | rigid | First pass | Preserve defocus. Treat sharp water droplets as foreground occlusion and inspect highlights. |
| [026](https://commons.wikimedia.org/wiki/File:Boat_on_the_Burj_Khalifa_Lake_at_night.jpg) | Boat | rigid | First pass | Keep the canopy supports and hull separate from the fountain reflection. |
| [027](https://commons.wikimedia.org/wiki/File:Bouteilles_de_rouge_AOC.jpg) | Front wine glass envelope | glass | Re-prompted | Check the overlapping bowls. Split liquid, clear rim and refracted background. |
| [028](https://commons.wikimedia.org/wiki/File:Brun_Jagermeister_Porsche_962C.jpg) | Racing car | rigid | First pass | Include the spoiler and tyres. Check underbody gaps and exclude the track. |
| [029](https://commons.wikimedia.org/wiki/File:Candela-unidade.jpg) | Candle flame | emission | First pass | Inspect the faint tip and halo separately from the luminous core. Treat emission as a separate pass. |
| [030](https://commons.wikimedia.org/wiki/File:Car_driving_along_a_road_surrounded_by_trees.jpg) | Distant car | rigid | First pass | Work at native scale and compare the tiny silhouette with the bike to its right. |
| [031](https://commons.wikimedia.org/wiki/File:Christian_Radich-173910.jpeg) | Sailing ship | fine | First pass | Protect mast and rigging gaps. Split the sails and hull from the sky. |
| [032](https://commons.wikimedia.org/wiki/File:Christmas_4.jpg) | Night sky | sky | First pass | Keep star points and recover fine snow covered needles as foreground holdouts. |
| [033](https://commons.wikimedia.org/wiki/File:City_view_with_blue_sky.jpeg) | Sky between towers | sky | First pass | Protect roof lines. Exclude reflections in glazing and water. |
| [034](https://commons.wikimedia.org/wiki/File:Ciudad_de_Buenos_Aires_2.jpg) | Sky above street | sky | First pass | Hold out balconies, cables and the suspended fitting. Preserve cloud coverage. |
| [035](https://commons.wikimedia.org/wiki/File:Close-up_of_espresso_machine_with_two_brown_coffee_cups.jpg) | Front coffee cup | rigid | First pass | Preserve the handle opening. Split the stream and exclude the cup behind. |
| [036](https://commons.wikimedia.org/wiki/File:Closeup-photography-of-white-gate-with-brass-colored-padlock-846288.jpg) | Orange padlock | rigid | First pass | Split shackle from body. Hold out the metal hasp where it passes through. |
| [037](https://commons.wikimedia.org/wiki/File:Colombo_Express_in_Altenwerder_at_night-799096.jpeg) | Right crane pair | fine | Re-prompted | Keep lit trusses and thin cable runs. Exclude the mirrored cranes below the waterline. |
| [038](https://commons.wikimedia.org/wiki/File:Curious_seagull-980729.jpeg) | Seagull | fur | First pass | Protect the fine leg gap, beak tip and feathers against the pale sky. |
| [039](https://commons.wikimedia.org/wiki/File:Doctors_Items.jpg) | Stethoscope | fine | First pass | Hold narrow dark tubing. Exclude the background inside the loop and split the earpieces. |
| [040](https://commons.wikimedia.org/wiki/File:Dr._Martens.jpg) | Yellow boot and laces | fine | First pass | Give the loose laces independent fine masks. Keep the sole above the shadow. |
| [041](https://commons.wikimedia.org/wiki/File:Dubai_Fountain_show_%28Pexels_692105%29.jpg) | Left water jet | atmosphere | First pass | Separate the bright plume and spray. Keep its reflection out of the coverage. |
| [042](https://commons.wikimedia.org/wiki/File:Earth_and_Clouds.jpeg) | Blue sky above cloud deck | sky | First pass | Keep a soft atmospheric horizon. Exclude blue gaps in the cloud deck. |
| [043](https://commons.wikimedia.org/wiki/File:Fitman.jpg) | Weightlifter | deforming | First pass | Split the limbs and torso around the bar. Exclude equipment and check both shoes. |
| [044](https://commons.wikimedia.org/wiki/File:Flowers_bloomed_in_spring_apparently.jpg) | Open magnolia bloom | deforming | First pass | Retain separated petals and soft pollen edges. Exclude buds behind. |
| [045](https://commons.wikimedia.org/wiki/File:Germinados.jpg) | Center seedling | fine | Re-prompted | Separate stem and leaflets. Hold out the soil and nearby sprouts. |
| [046](https://commons.wikimedia.org/wiki/File:Girl_in_headphones.jpg) | Dancer with headphones | hair | First pass | Separate moving hair and cable. Use a wide trimap on the airborne strands. |
| [047](https://commons.wikimedia.org/wiki/File:Gros_hamburger.jpg) | Burger | rigid | First pass | Keep bun and filling. Hold out the sauce cup and preserve lettuce contours. |
| [048](https://commons.wikimedia.org/wiki/File:Halcyon_smyrnensis-584636.jpeg) | Kingfisher | fur | First pass | Keep tail and beak tips. Hold out the wire behind the feet. |
| [049](https://commons.wikimedia.org/wiki/File:Hand_on_computer_keyboard.jpg) | Hand at keyboard | deforming | First pass | Preserve finger gaps. Separate the reflected key lights from skin. |
| [050](https://commons.wikimedia.org/wiki/File:Highland-cattle-1161694.jpg) | Near Highland cow | fur | First pass | Keep both long horns, silhouette hairs and chin. Hold out the animal behind. |
| [051](https://commons.wikimedia.org/wiki/File:Hill_with_cloudy_sky.jpeg) | Overcast sky | sky | First pass | Verify the dark ridge under dense cloud. Exclude highlights on the valley. |
| [052](https://commons.wikimedia.org/wiki/File:Iced_Tea.jpg) | Cocktail glass and garnish | glass | First pass | Split fruit, straw, liquid and glass aperture. Inspect stem against the table. |
| [053](https://commons.wikimedia.org/wiki/File:JU52_at_Jersey-638698.jpeg) | Central propeller | rigid | Blade splines | Separate hub and three blades. Exclude the radial engine behind the propeller. |
| [054](https://commons.wikimedia.org/wiki/File:Kalaripayattu_mock_combat_in_rural_Kerala.jpg) | Airborne fighter | deforming | First pass | Separate the weapon from the body. Preserve gaps around raised legs and arm. |
| [055](https://commons.wikimedia.org/wiki/File:Latvian_flag.jpg) | Flag fabric | deforming | First pass | Follow the curved cloth. Hold out the mast and preserve the narrow free tip. |
| [056](https://commons.wikimedia.org/wiki/File:Levi%27s_Stadium_2015_%281846039%29.jpg) | Playing field | rigid | First pass | Trace the pitch boundary under perspective. Exclude the stands and sideline clutter. |
| [057](https://commons.wikimedia.org/wiki/File:Light_bulb_and_keys_on_table.jpg) | Glowing bulb | glass | First pass | Split filament, clear bulb and base. Treat glow separately from opacity. |
| [058](https://commons.wikimedia.org/wiki/File:Man_cutting_with_angle_grinder.jpg) | Worker | deforming | First pass | Keep hard hat and clothing. Separate grinder and airborne dust. |
| [059](https://commons.wikimedia.org/wiki/File:Man_cycling_at_sunset.jpg) | Cyclist and bicycle | fine | Intersected dark key | Separate wheels from rider. Preserve openings, spokes and narrow low light edges. |
| [060](https://commons.wikimedia.org/wiki/File:Michel_Fugain_-_La_F%C3%AAte_Des_Solidarit%C3%A9s_2015.jpg) | Performer | hair | First pass | Protect raised fingers, hair and jacket. Check dark fabric against the stage. |
| [061](https://commons.wikimedia.org/wiki/File:Mircea_at_night-843085.jpeg) | Tall ship | fine | First pass | Split the hull from masts and rigging, then check open sky between the ropes and isolate the lamp glow. |
| [062](https://commons.wikimedia.org/wiki/File:Nature-forest-trees-fog.jpg) | Foggy sky | sky | First pass | Keep distant treetops on a soft transition layer and separate the dark foreground pines before changing the sky. |
| [063](https://commons.wikimedia.org/wiki/File:Norwegian_F-16_afterburners-122136.jpeg) | Fighter jet | rigid | First pass | Fit the fuselage and wing tips separately, preserve the thin rails and leave exhaust haze outside the hard silhouette. |
| [064](https://commons.wikimedia.org/wiki/File:Orangutan_with_infant.jpg) | Adult orangutan | fur | First pass | Split out the infant and foreground leaves, then check loose arm fur against the vegetation. |
| [065](https://commons.wikimedia.org/wiki/File:Person_holding_world_globe.jpg) | Handheld globe | rigid | First pass | Trace the sphere behind the fingers and use the fingertips as a separate foreground holdout. |
| [066](https://commons.wikimedia.org/wiki/File:Pexels-ajaybhargavguduru-948270.jpg) | Central flame | emission | First pass | Separate the bright flame core from smoke and fine tongues, then check the additive glow over a dark plate. |
| [067](https://commons.wikimedia.org/wiki/File:Pexels-andrea-piacquadio-774909.jpg) | Curly-haired sitter | hair | First pass | Keep the patterned blouse on an opaque core and inspect the loose curls at frame left against the bright wall. |
| [068](https://commons.wikimedia.org/wiki/File:Pexels-cesarperez209-733745.jpg) | White coupe | rigid | First pass | Separate the wheels and reflective glass, then check the bright light trails above the roof for spill. |
| [069](https://commons.wikimedia.org/wiki/File:Pexels-chris-leboutillier-929385.jpg) | Smoke plume | atmosphere | First pass | Split the smokestack from the plume and preserve fractional coverage around the sunlit wisps. |
| [070](https://commons.wikimedia.org/wiki/File:Pexels-daniel-bendig-887848.jpg) | Statue of Liberty | rigid | First pass | Mask the robe separately from the torch and crown spikes, then exclude the stone pedestal. |
| [071](https://commons.wikimedia.org/wiki/File:Pexels-daniel-joseph-petty-756790.jpg) | Canadian flag | deforming | First pass | Separate the pole and follow the folded hem where the white cloth meets the snowy peak. |
| [072](https://commons.wikimedia.org/wiki/File:Pexels-destiawan-nur-agustra-1011508.jpg) | Person with headscarf | deforming | First pass | Separate the glasses, hands and flowers, then check the scarf edge against the blurred background. |
| [073](https://commons.wikimedia.org/wiki/File:Pexels-george-becker-131616.jpg) | Standing chess king | rigid | First pass | Trace the glossy base separately from its cast shadow and retain the narrow cross at the top. |
| [074](https://commons.wikimedia.org/wiki/File:Pexels-george-desipris-818261.jpg) | Bearded face | hair | First pass | Isolate the beard and flyaways from the face core and test the fine white hairs over light gray. |
| [075](https://commons.wikimedia.org/wiki/File:Pexels-kevin-ku-577585.jpg) | Eyeglasses | glass | First pass | Split the rims and bridge from both lenses and keep refracted screen detail on a separate pass. |
| [076](https://commons.wikimedia.org/wiki/File:Pexels-krysten-merriman-20787.jpg) | Tabby cat head | fur | First pass | Keep ear tufts and whiskers on a detail pass and check the soft chin against the bright paw. |
| [077](https://commons.wikimedia.org/wiki/File:Pexels-mentatdgt-1206059.jpg) | Group against wall | deforming | Seven selectors | Split the overlapping people at their linked arms and reopen the small gaps between shoes. |
| [078](https://commons.wikimedia.org/wiki/File:Pexels-photo-1181717.jpg) | Seated person at right | hair | First pass | Split the curls from the shirt, then isolate the hands where they overlap the bright table. |
| [079](https://commons.wikimedia.org/wiki/File:Pexels-photo-312599.jpg) | Dog under desk | fur | First pass | Split off the wooden supports and keep stripes of sunlight inside the dog coverage. |
| [080](https://commons.wikimedia.org/wiki/File:Pexels-rakicevic-nenad-753994.jpg) | Walking silhouette | deforming | First pass | Separate the hanging camera and strap, then check both feet against the dark ridge. |
| [081](https://commons.wikimedia.org/wiki/File:Pexels-tim-mossholder-1000653.jpg) | Central jellyfish bell | glass | First pass | Separate the transparent bell from its threadlike tentacles and retain the blue transmission. |
| [082](https://commons.wikimedia.org/wiki/File:Pexels-victorfreitas-733767.jpg) | Saxophone | fine | First pass | Mask the fingers in front and reopen the sunset gaps between the bell and the body tube. |
| [083](https://commons.wikimedia.org/wiki/File:Pexels-wendy-wei-1190297.jpg) | Concert audience | deforming | Re-prompted | Keep raised hands distinct from the stage and inspect the bright gaps between fingers. |
| [084](https://commons.wikimedia.org/wiki/File:Pintura_met%C3%A1lica.jpg) | Parked sedan | rigid | First pass | Split the glazing and wheels from the body and leave the ground shadow on its own pass. |
| [085](https://commons.wikimedia.org/wiki/File:Professional_surfing.jpg) | Surfer | deforming | First pass | Split the board and spray from the rider and inspect the tiny gap between the legs. |
| [086](https://commons.wikimedia.org/wiki/File:Quadcopter_camera_drone_in_flight.jpg) | Camera drone | rigid | First pass | Isolate the spinning propellers on a soft layer and keep the open landing gear clear. |
| [087](https://commons.wikimedia.org/wiki/File:Rainbow_LGBT_umbrella.jpg) | Red umbrella panel | deforming | First pass | Follow the curved fabric seams and split the dark ribs from the red canopy. |
| [088](https://commons.wikimedia.org/wiki/File:Romania_Transfagarasan.jpg) | Foreground mountain road | rigid | First pass | Follow the near stretch up to the first bend and mask the encroaching rocks separately. |
| [089](https://commons.wikimedia.org/wiki/File:SH-Beykoz_rear_view-879479.jpeg) | Ferry | rigid | First pass | Split the mast and rails from the hull and keep the wake and passing birds separate. |
| [090](https://commons.wikimedia.org/wiki/File:Sport-green-wire.jpg) | Chain-link fence | fine | First pass | Trace individual wires through the intersections and reopen every diamond against the green pitch. |
| [091](https://commons.wikimedia.org/wiki/File:Three_3_prong_windmills.jpg) | Nearest wind turbine | rigid | First pass | Separate the rotor from the tower and confirm all three blade tips against the clouds. |
| [092](https://commons.wikimedia.org/wiki/File:Trichoglossus_moluccanus_headshot.jpg) | Lorikeet | fur | First pass | Give the beak a firm edge and keep the fine crown and neck feathers on a soft layer. |
| [093](https://commons.wikimedia.org/wiki/File:Tshirt.jpg) | Foreground white shirt | deforming | Re-prompted | Separate the wooden hanger and neighboring shirts and check the defocused shoulder seam. |
| [094](https://commons.wikimedia.org/wiki/File:Two_orange_tigers-814898.jpg) | Larger tiger at left | fur | First pass | Separate the neighboring tiger at the shoulder and hold out the foreground rock between paws. |
| [095](https://commons.wikimedia.org/wiki/File:Vancouver_Police_Dodge_Charger_at_Night.jpg) | Police car | rigid | First pass | Split out the foreground posts and chains and keep the taillight reflection off the car matte. |
| [096](https://commons.wikimedia.org/wiki/File:White_and_Red_Qantas_Airplane_Fly_High_Under_Blue_and_White_Clouds.jpeg) | Landing airliner | rigid | First pass | Separate the landing gear and engines and check narrow sky gaps under the wings. |
| [097](https://commons.wikimedia.org/wiki/File:Woman_afro_glasses_blue_top.jpg) | Seated person in blue | hair | First pass | Split the glasses and curls from the face and cut around the chair beneath the hands. |
| [098](https://commons.wikimedia.org/wiki/File:Woman_mechanic_working_on_engine.jpeg) | Mechanic | deforming | First pass | Separate the helmet and gloved hands and check where the dark apron meets the machinery. |
| [099](https://commons.wikimedia.org/wiki/File:%ED%9D%B0%EC%A0%90%ED%8C%94%EB%9E%91%EB%82%98%EB%B9%84.jpg) | Butterfly | fine | First pass | Separate the antennae and legs from the patterned wings and keep the white spots inside the matte. |
| [100](https://commons.wikimedia.org/wiki/File:Lions_in_the_wild.webm) | Nearest lion | fur | Flow and holdouts | Separate the tail and legs from grass and the more distant animal. Verify shape during the turn. |
