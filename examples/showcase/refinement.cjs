// A matte-only contact sheet from a "refine" package. No source pixels.
// node examples/showcase/refinement.cjs path/to/package out.gif X Y SIZE [END_X]
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const { chromium } = require("playwright");

async function compose({ src, f, progress, size }) {
  const img = new Image();
  img.src = src;
  await img.decode();
  const canvas = document.createElement("canvas");
  canvas.width = 1160;
  canvas.height = 402;
  const c = canvas.getContext("2d", { alpha: false });
  c.imageSmoothingQuality = "high";
  const fill = (color,x,y,w,h) => {
    c.fillStyle = color;
    c.fillRect(x,y,w,h);
  };
  const write = (value,x,y,color,font = "bold 15px monospace") => {
    c.fillStyle = color;
    c.font = font;
    c.fillText(value,x,y);
  };
  const ink = "#161a20", lime = "#c5f47c", white = "#eff4f7", blue = "#68d6ff", warm = "#ffb277";
  fill(ink,0,0,1160,402);
  write("Edge refinement",24,36,white,"bold 23px Arial");
  write(size+" × "+size+" px",234,35,"#b6c2ce");
  fill("#465059",399,27,617,3);
  const position = Math.round(progress*617);
  fill(lime,399,27,position,3);
  fill(lime,398+position,20,3,17);
  write(String(f).padStart(4,"0"),1085,36,lime,"bold 20px monospace");
  ["Selection","Trimap","Stable alpha","Correction ×8"].forEach((label,i)=>{
    const x = 24+280*i;
    const accent = [white,blue,lime,warm][i];
    c.drawImage(img,272*i,0,272,272,x,57,272,272);
    if(i===1 || i===3) {
      // False color for the three trimap labels and the absolute correction.
      const pixels = c.getImageData(x,57,272,272);
      for(let j=0;j<pixels.data.length;j+=4){
        const a=pixels.data[j];
        const color = i===1 ? (a<60 ? [0,0,0] : a>185 ? [255,255,255] : [37,125,176])
          : [a,a*0.68,a*0.39];
        pixels.data.set(color,j);
      }
      c.putImageData(pixels,x,57);
    }
    write("0"+(i+1),x,368,accent,"bold 16px monospace");
    write(label,x+38,369,white,"bold 20px Arial");
    fill(accent,x,382,22,2);
  });
  return canvas.toDataURL("image/png").split(",")[1];
}

async function make(tmp) {
  const [dir,out,...crop]=process.argv.slice(2);
  const [x,y,size,endX=x] = crop.map(Number);
  if (!dir || !out || ![x,y,size,endX].every(Number.isInteger) || size<=0 || fs.existsSync(out))
    throw Error("Supply a refinement package, new GIF path and integer X Y SIZE [END_X]");
  const load = name => JSON.parse(fs.readFileSync(path.join(dir,name),"utf8"));
  const {first,last,stages}=load("report.json");
  const {width,height,fps}=load("refined.roto");
  if (Math.min(x,endX,y)<0 || Math.max(x,endX)+size>width || y+size>height)
    throw Error("Crop exceeds the plate");
  const guide=stages.find(n=>n.endsWith("_trimap"));
  if(!guide) throw Error("Select a package containing a trimap pass");
  const names=["selector",guide,"stable","correction"];
  const ffmpeg=args=>execFileSync("ffmpeg",["-nostdin","-loglevel","error","-n",...args]);
  const inputs=names.flatMap(n=>["-start_number",String(first),"-i",path.join(dir,n,"matte.%04d.png")]);
  const filters=names.map((_,i)=>"["+i+":v]crop="+size+":"+size+":round("+x+"+"+(endX-x)+"*n/"+Math.max(last-first,1)+"):"+y+
    (i===3?",lut=y='val*8'":"")+",scale=272:272:flags="+(i===1?"neighbor":"lanczos")+",format=gray[p"+i+"]");
  filters.push("[p0][p1][p2][p3]hstack=inputs=4");
  ffmpeg([...inputs,"-filter_complex",filters.join(";"),"-frames:v",String(last-first+1),path.join(tmp,"in%d.png")]);
  const browser=await chromium.launch({executablePath:process.env.CHROME_BIN});
  try {
    const page=await browser.newPage();
    for(let f=first; f<=last; f++){
      const n=f-first+1;
      const src="data:image/png;base64,"+fs.readFileSync(path.join(tmp,"in"+n+".png")).toString("base64");
      const data=await page.evaluate(compose,{src,f,size,progress:(f-first)/Math.max(1,last-first)});
      fs.writeFileSync(path.join(tmp,"final"+n+".png"),Buffer.from(data,"base64"));
    }
  } finally { await browser.close(); }
  ffmpeg(["-framerate",String(Math.min(fps,25)),"-i",path.join(tmp,"final%d.png"),
    "-filter_complex","split[a][b];[a]palettegen=reserve_transparent=0[p];[b][p]paletteuse=dither=none",
    "-loop","0",out]);
}
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),"refine-gif-"));
make(tmp).finally(()=>fs.rmSync(tmp,{recursive:true,force:true})).catch(e=>{ console.error(e); process.exitCode=1; });
