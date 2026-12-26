/**
 * Make the README loop from a fresh Coast Run project. The full-size combined
 * alpha and the three splits all come from rotoisfun, including shutter blur.
 * Requires Node, Playwright Chromium, rotoisfun and FFmpeg on PATH.
 *
 *   node examples/showcase/reel.cjs coast-run/coast.roto coast.gif
 */
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const { chromium } = require("playwright");

const splits = ["paint", "glass", "wheels"];
const colors = { paint: "#c5f47c", glass: "#68d6ff", wheels: "#ffb277" };

// A contact sheet drawn in Chromium, using the project's full-res coordinates.
// Only the guides are drawn here. The PNG alpha is displayed over black.
async function composite({ frame, keys, splines, colors, images, wipe }) {
  const matting = wipe > 0.5;
  const canvas = document.createElement("canvas");
  const width = canvas.width = 896;
  const height = 504, bar = 54;
  canvas.height = height + bar;
  const c = canvas.getContext("2d", { alpha: false });
  c.imageSmoothingQuality = "high";
  const rect = (color,x,y,w,h) => {
    c.fillStyle = color;
    c.fillRect(x,y,w,h);
  };
  const dot = (color,x,y,r) => {
    c.fillStyle = color;
    c.beginPath(); c.arc(x,y,r,0,Math.PI*2); c.fill();
  };
  const label = (text,x,y,color,font = "bold 16px monospace") => {
    c.fillStyle = color;
    c.font = font;
    c.fillText(text,x,y);
  };
  const ink = "#161a20", lime = colors.paint;
  const data = {};
  await Promise.all(Object.entries(images).map(async ([name,src]) => {
    const img = new Image();
    img.src = src;
    await img.decode();
    data[name] = img;
  }));

  c.save();
  c.translate(0,bar);
  const y = -Math.round(wipe * 120);
  if (data.plate) {
    c.drawImage(data.plate,0,y,width,height);
    c.save();
    c.translate(0,y);
    c.scale(width/1920,width/1920);
    const add = ([x,y],[a,b]) => [x+a,y+b];
    for (const {channel,points} of splines) {
      const color = colors[channel];
      c.beginPath();
      c.moveTo(...points[0].p);
      for (let j=0; j<points.length; j++) {
        const a = points[j], b = points[(j+1)%points.length];
        c.bezierCurveTo(...add(a.p,a.o),...add(b.p,b.i),...b.p);
      }
      c.closePath();
      c.lineJoin = "round";
      c.strokeStyle = "#10171de6"; c.lineWidth = 9; c.stroke();
      c.strokeStyle = color; c.lineWidth = 4.5; c.stroke();
      if (channel === "paint") {
        for (const i of [3,4,5,7,13,18]) {
          const pt = points[i];
          for (const offset of [pt.i,pt.o]) {
            const handle = add(pt.p,offset);
            c.beginPath(); c.moveTo(...pt.p); c.lineTo(...handle);
            c.strokeStyle = ink; c.lineWidth = 5; c.stroke();
            c.strokeStyle = "#f4f6ed"; c.lineWidth = 2.5; c.stroke();
            dot(ink,...handle,8); dot("#f4f6ed",...handle,4.7);
          }
        }
      }
      for (const {p:[x,y]} of points) {
        rect(ink,x-9,y-9,18,18);
        rect(color,x-6,y-6,12,12);
      }
    }
    c.restore();
  }

  if (data.alpha) {
    const end = Math.round(width * wipe);
    c.save();
    c.beginPath(); c.rect(0,0,end,height); c.clip();
    rect("#000",0,0,width,height);
    c.drawImage(data.alpha,0,y,width,height);
    c.restore();
    if (wipe < 1) rect(lime,end-1,0,2,height);

    const row = height - Math.round(wipe * 188);
    rect("#000",0,row,width,188);
    rect("#393f44",0,row,width,1);
    Object.keys(colors).forEach((name,i) => {
      const x = Math.round(width*i/3);
      if (i) rect("#393f44",x,row,1,188);
      rect(colors[name],x+16,row+17,10,10);
      label(name+".A",x+36,row+28,"#f1f3f5");
      c.drawImage(data[name],x+6,row+30,286,161);
    });
  }
  c.restore();

  // Key diamonds come from the shot. One playhead drives both directions.
  rect(ink,0,0,width,bar);
  c.save();
  c.translate(15,9);
  c.strokeStyle = lime; c.lineWidth = 4;
  c.stroke(new Path2D("M4 30L8 13C12 -1 36 2 31 16C27 26 9 28 10 20C11 13 21 21 26 30"));
  for (const [x,y] of [[4,30],[8,13],[26,30]]) rect(lime,x-3,y-3,6,6);
  c.restore();
  label(matting ? "Alpha + splits" : "Animated splines",64,34,"#f1f3f5","bold 20px Arial, sans-serif");
  const position = f => 279 + Math.round(244 * (f - keys[0]) / (keys.at(-1) - keys[0]));
  const cursor = position(frame);
  rect("#59636a",279,26,244,2);
  rect(lime,279,26,cursor-279,2);
  for (const key of keys) {
    c.save();
    c.translate(position(key),27); c.rotate(Math.PI/4);
    rect(ink,-6,-6,12,12);
    rect(key <= frame ? lime : "#97a2ab",-4,-4,8,8);
    c.restore();
  }
  rect("#f7fcff",cursor-1,14,2,26);
  label(String(frame),544,33,lime,"bold 18px monospace");
  Object.keys(colors).forEach((name,i) => {
    rect(colors[name],619+i*90,22,10,10);
    label(name,637+i*90,33,"#e3e7ed","bold 15px Arial, sans-serif");
  });
  return canvas.toDataURL("image/png").split(",")[1];
}

async function reel(file,output,tmp) {
  const project = JSON.parse(fs.readFileSync(file,"utf8"));
  const {first,last,fps,shapes} = project;
  const keys = Object.keys(shapes[0].keys).map(Number);
  const bin = process.env.ROTOISFUN_BIN || "rotoisfun";
  for (const name of ["alpha",...splits]) {
    execFileSync(bin,["render",file,"--channel",name,"--samples","8","--shutter","0.5","--check-temporal",
      "--format","png","--output",path.join(tmp,name)],{stdio:"inherit"});
  }
  const image = (file,type="png") =>
    "data:image/"+type+";base64,"+fs.readFileSync(file).toString("base64");
  const browser = await chromium.launch({executablePath:process.env.CHROME_BIN});
  try {
    const page = await browser.newPage();
    let n = 0, cachedFrame, cachedSplines;
    async function draw(frame,wipe) {
      const images = {};
      if (wipe < 1) {
        images.plate = image(path.join(path.dirname(file),project.source.replace("####",frame)),"jpeg");
        if (cachedFrame !== frame) {
          cachedFrame = frame;
          // Show the visible boundaries. The holdout sits behind the glass.
          cachedSplines = shapes.filter(s => s.mode !== "subtract").map(({id,channel}) => {
            const args = ["inspect",file,"--id",id,"--frame",String(frame)];
            const {key} = JSON.parse(execFileSync(bin,args));
            return {channel,points:key.points};
          });
        }
      }
      if (wipe > 0) {
        for (const name of ["alpha",...splits]) {
          images[name] = image(path.join(tmp,name,`matte.${frame}.png`));
        }
      }
      const result = await page.evaluate(composite,{frame,keys,splines:cachedSplines,colors,images,wipe});
      fs.writeFileSync(path.join(tmp,`${n++}.png`),Buffer.from(result,"base64"));
    }
    const ease = i => (1 - Math.cos(Math.PI*i/16))/2;
    for (let f=first; f<=last; f++) await draw(f,0);
    for (let i=1; i<16; i++) await draw(last,ease(i));
    for (let f=last; f>=first; f--) await draw(f,1);
    for (let i=15; i>=1; i--) await draw(first,ease(i));
  } finally { await browser.close(); }

  // One palette for the loop. Per-frame palettes make even static colors pulse.
  const input = ["-loglevel","error","-framerate",String(fps),"-i",path.join(tmp,"%d.png")];
  const palette = path.join(tmp,"palette.png");
  execFileSync("ffmpeg",[...input,"-vf","palettegen","-frames:v","1","-update","1",palette]);
  execFileSync("ffmpeg",[...input,"-i",palette,"-lavfi","paletteuse=dither=none:diff_mode=rectangle",
    "-loop","0","-n",output]);
}

const [file,output] = process.argv.slice(2);
if (!file || !output || fs.existsSync(output)) {
  throw Error("Pass the generated coast.roto and a new destination GIF");
}
const tmp = fs.mkdtempSync(path.join(os.tmpdir(),"coast-reel-"));
reel(file,output,tmp)
  .finally(() => fs.rmSync(tmp,{recursive:true,force:true}))
  .catch(error => { console.error(error); process.exitCode = 1; });
