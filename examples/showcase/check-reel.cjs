/**
 * Regression check for the Coast Run GIF only. All four mattes translate as
 * one rigid object, so their alpha-weighted centers should follow the same
 * motion after accounting for shutter, preview scaling and GIF quantization.
 * No general-purpose estimation of plate motion is implied here.
 */
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const [file, gif] = process.argv.slice(2);
if (!file || !gif) throw Error("Pass the generated coast.roto and the GIF to check");

const {first, last, shapes, width, height} = JSON.parse(fs.readFileSync(file));
const keys = shapes[0].keys;
const frames = Object.keys(keys).map(Number);
const gray = execFileSync("ffmpeg", ["-v","error","-i",gif,"-fps_mode","passthrough",
  "-pix_fmt","gray","-f","rawvideo","-"], {maxBuffer: 80*1024*1024});
const stride = 896*558;
if (gray.length !== 128*stride) throw Error("Expected 128 frames at 896 × 558");

// Independently integrate an authored landmark over the eight shutter bins.
function position(frame,axis) {
  let total = 0;
  const anchor = f => keys[f].points[0].p[axis];
  for (let i=0; i<8; i++) {
    const t = Math.max(first,Math.min(last,frame+(i-3.5)/16));
    const a = frames.findLast(f=>f<=t), b = frames.find(f=>f>=t);
    total += a===b ? anchor(a) : anchor(a)+(anchor(b)-anchor(a))*(t-a)/(b-a);
  }
  return total/8;
}

const regions = {
  // Left, top, sampled width and height, displayed plate width and height.
  alpha: [0,54,896,316,896,504],
  paint: [6,405,286,152,286,161],
  glass: [305,405,286,152,286,161],
  wheels: [603,405,286,152,286,161]
};
for (const [channel,[left,top,w,h,sx,sy]] of Object.entries(regions)) {
  const offsets = [];
  for (let f=first; f<=last; f++) {
    const start = (64+last-f)*stride; // The return pass plays in reverse.
    let area=0, x=0, y=0;
    for (let v=top; v<top+h; v++) {
      for (let u=left; u<left+w; u++) {
        const a = gray[start+v*896+u];
        area+=a; x+=u*a; y+=v*a;
      }
    }
    if (!area) throw Error(`Empty ${channel} at ${f}`);
    offsets.push([x/area-position(f,0)*sx/width, y/area-position(f,1)*sy/height]);
  }
  const [mx,my] = offsets[Math.floor(offsets.length/2)];
  const peak = Math.max(...offsets.map(([x,y])=>Math.hypot(x-mx,y-my)));
  console.log(JSON.stringify({channel,frames:offsets.length,max_centroid_error_px:peak}));
  if (!(peak < 0.1)) process.exitCode = 1;
}
