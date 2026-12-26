/**
 * Coast Run • 49 frames of original, synthetic racing artwork.
 * The paint and the matte both use the same cubic outlines. Recreate the
 * shot with Node and Playwright's Chromium, or supply CHROME_BIN.
 *
 *   node examples/showcase/coast.cjs /tmp/coast-run
 *   rotoisfun serve /tmp/coast-run/coast.roto
 */
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

// [x, y, handle in x, in y, out x, out y] in top-left plate coordinates.
const shell = [
  [160, 544], [168, 501], [258, 514], [493, 484, -105, 12, 118, -14],
  [770, 353, -107, 22, 72, -15], [974, 346, -65, -12, 93, 17],
  [1263, 493, -86, -43, 82, 9], [1539, 533, -63, -23, 55, 20],
  [1733, 660, -70, -67, 11, 11], [1750, 703, -2, -15], [1756, 745],
  // The wheel wells overlap the upper tire edges by four plate pixels.
  [1592, 772], [1592, 714, 0, 0, 0, -86], [1437, 559, 86, 0, -86, 0],
  [1282, 714, 0, -86], [1279, 790], [637, 790], [632, 713, 0, 0, 0, -88],
  [473, 554, 88, 0, -88, 0], [314, 713, 0, -88], [309, 750], [191, 713],
  [164, 646], [187, 638], [182, 567]
];
const glass = [
  [625, 500, -14, 0, 23, -25], [789, 373, -60, 17, 44, -12],
  [961, 366, -50, -6, 90, 11], [1210, 495, -61, -33], [1203, 501]
];
function tire(x, y, r) {
  const d = +(r * 0.55228475).toFixed(4);
  return [[x,y-r,-d,0,d,0],[x+r,y,0,-d,0,d],
          [x,y+r,d,0,-d,0],[x-r,y,0,d,0,-d]];
}
// Inset the holdout behind the glass. Two half-covered edge samples
// composited over each other would leave a translucent line in the union.
const opening = glass.map(([x,y,...handles]) => [
  909 + (x-909)*0.955, 439 + (y-439)*0.955, ...handles.map(v => v*0.955)
]);
const layers = [
  ["Bodywork", "paint", shell],
  ["Rear slick", "wheels", tire(473, 713, 163)],
  ["Front slick", "wheels", tire(1437, 714, 159)],
  ["Window cutout", "paint", opening, "subtract"],
  ["Side glass", "glass", glass]
];
// Keep the full silhouette in frame as the camera eases alongside the car.
const poses = [
  [0,-134,0],[6,-114,-8],[13,-43,3],[18,-16,-4],[24,0,0],
  [30,8,-3],[36,37,5],[42,92,-7],[48,137,2]
];
function geometry(knots, dx, dy) {
  return knots.map(([x,y,a=0,b=0,c=0,d=0]) => ({
    p:[x+dx,y+dy], i:[a,b], o:[c,d]
  }));
}
const project = {
  version:1, revision:0, width:1920, height:1080, first:1001, last:1049, fps:24,
  source:"coast_run.####.jpg",
  brief:"Separate the painted bodywork, side glass and tires of car 27. Exclude its ground shadow and leave the window opening clear on the paint pass.",
  shapes:layers.map(([id,channel,knots,mode="add"])=>({
    id, channel, mode,
    keys:Object.fromEntries(poses.map(([t,x,y])=>[1001+t,{
      points:geometry(knots,x,y), feather:channel==="wheels"?2:1.5
    }]))
  }))
};

function paint({ t, dx, dy, shapes }) {
  const canvas = document.createElement("canvas");
  canvas.width=1920;
  canvas.height=1080;
  const c=canvas.getContext("2d");
  let seed=27;
  const rnd=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
  const grad=(x,y,u,v,...colors)=>{
    const g=c.createLinearGradient(x,y,u,v);
    colors.forEach((f,j)=>g.addColorStop(j/(colors.length-1),f));
    return g;
  };
  const rect=(f,x,y,w,h)=>{c.fillStyle=f;c.fillRect(x,y,w,h)};
  const fill=(f,p)=>{c.fillStyle=f;c.fill(typeof p==="string"?new Path2D(p):p)};
  const line=(f,w,p)=>{
    c.strokeStyle=f; c.lineWidth=w; c.stroke(new Path2D(p));
  };
  const disc=(f,x,y,r,b=r)=>{
    c.beginPath(); c.ellipse(x,y,r,b,0,0,2*Math.PI); c.fillStyle=f; c.fill();
  };
  const curve=knots=>{
    const p=new Path2D();
    p.moveTo(...knots[0].p);
    for(let i=0;i<knots.length;i++){
      const a=knots[i], b=knots[(i+1)%knots.length];
      p.bezierCurveTo(a.p[0]+a.o[0],a.p[1]+a.o[1],
        b.p[0]+b.i[0],b.p[1]+b.i[1],...b.p);
    }
    p.closePath();
    return p;
  };
  const body=curve(shapes[0]), canopy=curve(shapes[4]);
  const ink="#11192d", midnight="#0c1021", pearl="#fff3cd";
  const drift=t-24;

  // Layered headlands and a low hanging sun.
  rect(grad(0,0,0,558,"#167292","#5eb5bf","#f6dbac","#ffb371"),0,0,1920,590);
  const glow=c.createRadialGradient(1435,243,156,1435,243,492);
  glow.addColorStop(0,"#ffe7a873");
  glow.addColorStop(1,"#fff9b500");
  rect(glow,0,0,1920,565);
  disc(grad(0,60,0,430,"#fffce7","#ffecb7","#ffd081"),1435,243,171);
  for(let i=0;i<38;i++){
    const y=95+rnd()*280, x=rnd()*2060-200-drift*0.8;
    rect("#ffedd839",x,y,25+rnd()*280,0.5+rnd()*2.2);
  }
  c.save();
  c.translate(-drift*1.35,0);
  fill("#ce9880","M-80 528L-80 175L405 277 489 265 661 317 785 293 982 356 1038 346 1265 423 1355 425 1500 453 1600 425 1830 302 1879 318 2100 244 2100 556Z");
  fill("#977986","M-80 553V205L175 245 407 316 570 294 702 361 807 335 949 405 1008 391 1329 478 1691 456 1890 375 2100 329 2100 556Z");
  fill("#535c77","M-80 554V262L80 222 202 264 322 237 672 381 756 381 938 451 1126 476 1264 532Z");
  c.restore();
  rect(grad(0,485,0,620,"#ffcf91","#6daeae","#458a9a"),0,474,1920,146);
  for(let i=0;i<130;i++){
    const x=1170+rnd()*570,y=473+rnd()*100;
    rect("#ffebb0a1",x,y,3+rnd()*83,rnd()*2.3);
  }
  c.save();
  c.translate(-drift*4,0);
  fill("#243853","M-140 627V170L106 254 204 321 265 305 431 408 535 433 623 482 720 510 760 624Z");
  fill("#19283d","M-140 610V205L52 273 241 453 368 505 580 617Z");
  fill("#384660","M1420 565L1560 524 1638 497 1710 499 1784 456 1893 434 1935 395 2090 374V575Z");
  c.restore();

  // Wind-bent palms. Painted fronds alternate long tapered blades.
  function palm(x,y,s,lean) {
    c.save(); c.translate(x-drift*6,y); c.scale(s,s);
    fill("#12283a",`M-12 0Q-24 -185 ${lean} -328L${lean+9} -328Q-4 -194 16 0Z`);
    c.translate(lean,-326);
    for(let j=0;j<14;j++){
      c.save(); c.rotate(j*0.455+rnd()*0.16);
      c.scale(0.65+rnd()*0.57,0.58+rnd()*0.50);
      const color=j%3===0?"#1e3a47":"#112b3d";
      fill(color,"M0 0Q67 -43 136 14Q80 -18 0 7Z");
      for(let k=0;k<12;k++){
        const a=12+k*9.5, b=-14*Math.sin(a/128*Math.PI);
        fill(color,`M${a} ${b-3}l${29-k} ${29-k*1.4}L${a+10} ${b-4}Z`);
      }
      c.restore();
    }
    c.restore();
  }
  palm(1792,552,0.73,49);
  palm(150,535,1.22,72);
  palm(356,505,0.78,115);
  for(const [x,y,s] of [[935,162,1],[1015,124,0.65],[1082,151,0.5],[891,127,0.44]]){
    c.save(); c.translate(x-drift,y); c.scale(s,s);
    fill("#335a66","M-27 -9Q-11 -7 -1 1Q11 -10 28 -8Q12 -6 0 7Q-8 -2 -27 -9Z");
    c.restore();
  }

  // Catch fencing and streaks on the asphalt.
  rect("#333148",0,577,1920,178);
  for(let j=-1;j<11;j++)rect("#332537",j*226-(drift*31%226),514,12,120);
  rect("#514456",0,520,1920,23);
  rect("#ffe2a6",0,519,1920,3);
  rect("#1d2033",0,530,1920,7);
  rect("#c98567",0,563,1920,7);
  rect("#e7a573",0,575,1920,23);
  rect("#433849",0,593,1920,15);
  rect(grad(0,604,0,1050,"#775255","#483441","#29283c","#131e35"),0,610,1920,480);
  for(let i=0;i<300;i++){
    const y=612+rnd()*470, x=((rnd()*2500-40*drift+2500)%2500)-420;
    rect(i%3?"#ffbb7b12":"#030f2639",x,y,24+rnd()*520,0.5+rnd()*3.2);
  }
  rect("#ffb565",0,641,1920,8);
  rect("#e47346",0,656,1920,5);
  for(let j=-1;j<3;j++){
    const x=j*1720-(-180+drift*84)%1720;
    rect(grad(x,0,x+1300,0,"#f8cb8500","#ffce95","#ea9c6a","#f8bf8500"),x,956,1300,23);
  }
  rect("#c481605c",0,1038,1920,4);
  c.save(); c.translate(dx,dy);
  disc("#1c101e85",899,842,961,57);
  disc("#0b0c1a",916,841,852,35);
  disc("#060918",485,873,249,13);
  disc("#060918",1437,870,219,11);

  // Tire sidewalls, spun alloys, brake discs and center locks.
  function wheel(x,y,r) {
    c.save(); c.translate(x,y); c.scale(r/150,r/150);
    const steel=grad(-58,-128,40,107,"#fff8dd","#7897a4","#34404f","#fce2b3");
    disc(grad(0,-151,0,101,"#48404b",ink,"#080b19"),0,0,150);
    disc("#080a15",0,0,143);
    disc("#171829",0,0,138);
    const spin=c.createConicGradient(drift*0.41,0,0);
    for(const [u,color] of [[0,"#171829"],[0.16,"#423339"],[0.23,"#171829"],[0.71,"#171829"],[0.83,"#30303b"],[1,"#171829"]])spin.addColorStop(u,color);
    disc(spin,0,0,135);
    disc("#040818",0,0,113); disc(steel,0,0,107);
    disc("#1b2131",0,0,101); disc("#937b6d",0,0,93);
    disc("#0a0c1a",0,0,89); disc("#514451",0,0,77);
    disc("#302936",0,0,75);
    fill("#f6461a","M-78 -33L-55 -41 -46 24 -61 44 -82 37Z");
    c.rotate(drift*0.41);
    for(let i=0;i<12;i++){
      c.rotate(Math.PI/6);
      fill("#998776","M-8 -10L-6 -90 8 -90 3 -8Z");
      fill("#5e514e","M-1 -12L7 -92 12 -92 6 -11Z");
      line("#d7ac78",2,"M-5 -87L-7 -26");
      disc("#120f21",0,-97,2);
    }
    disc("#201c28",0,0,37); disc(steel,0,0,30);
    disc("#251d26",0,0,22); disc("#e24524",0,0,15);
    disc("#721c28",0,0,9);
    c.restore();
  }
  wheel(473,713,163); wheel(1437,714,159);
  c.save(); c.clip(body);
  rect(grad(0,339,0,794,"#ffce70","#ff782b","#fc4520","#de2f1e","#922538"),130,310,1650,500);
  fill("#ffbc69","M165 500L524 444 799 315 1028 300 1420 476 1696 500 1744 659Q1640 563 1515 545L1225 512 892 357 765 368 536 509 163 529Z");
  fill("#f94d13","M152 535L482 500 644 496 701 505 735 540 175 621Z");
  fill("#cb1e23","M148 604Q559 526 1229 521L1747 600 1750 626 1097 597 451 668 176 664Z");
  fill("#fe6d18","M198 628Q547 546 1383 535L1777 629 1777 680 483 684 180 676Z");
  fill("#f34210","M178 615Q634 567 1431 555L1756 612 1756 661 483 684 180 676Z");
  fill("#ff9941","M1079 523L1505 512Q1679 567 1728 662L1574 629 1437 559 1285 574Z");
  fill("#fe4418","M1274 560Q1515 472 1765 661L1754 707 1290 698Z");
  fill("#92182a","M175 673L649 690 1352 658 1770 676 1780 782 402 819 171 731Z");
  fill("#ce2119","M563 693L1353 672 1276 744 645 763Z");
  fill("#481e30","M400 775L1426 733 1772 702 1767 750 150 835Z");
  fill(ink,"M200 778L1759 736 1773 788 227 849Z");
  line("#f89153",4,"M159 659L1279 654M1685 712L1757 704M636 765L1281 744");
  fill(midnight,"M144 535L344 534 320 567 149 584Z");
  fill("#fc1644","M169 543L311 542 302 555 179 560Z");
  line("#ffb595",3,"M171 543L311 542");
  fill(ink,"M133 631L302 614 276 648 151 655Z");
  fill(ink,"M212 671L321 687 310 733 218 697Z");
  fill("#331b29","M1086 691L1274 614 1249 728 732 756Z");
  fill("#16192a","M1100 696L1232 657 1216 710 906 737Z");
  fill("#f72811","M648 747L1104 694 1219 673 1091 714 658 760Z");
  line("#7b1d1b",2.5,"M776 353L777 503 725 544 708 719Q711 735 751 735L1070 700 1156 511 1061 416");
  line("#ffb45c",2.5,"M780 507L729 545 712 713");
  line("#ffd899",4,"M649 521L1282 511M1514 539Q1642 562 1735 664");
  fill(ink,"M757 546L818 544 807 554 759 556Z");
  fill(ink,"M1647 590L1773 625 1755 673 1679 650 1636 604Z");
  fill(pearl,"M1651 604L1730 636 1736 659 1683 643Z");
  fill("#5b1d2b","M1650 684L1748 673 1756 717 1664 726Z");
  fill(ink,"M1672 688L1751 681 1752 702 1664 710Z");
  for(let i=0;i<6;i++) {
    c.save(); c.translate(548+17*i,491-i*2.7);
    fill("#302238","M0 0L42 -38 55 -38 12 0Z"); c.restore();
  }
  line("#eed6b6",5,"M644 679L1249 669M644 689L1249 679");
  for(const [x,r] of [[473,172],[1437,168]]){
    c.beginPath(); c.arc(x,715,r,Math.PI,2*Math.PI);
    c.strokeStyle="#691926"; c.lineWidth=17; c.stroke();
    c.beginPath(); c.arc(x,715,r+10,3.55,5.87);
    c.strokeStyle="#ffab46"; c.lineWidth=4; c.stroke();
  }
  disc(pearl,925,633,101);
  c.save(); c.translate(920,634); c.transform(1,0,-0.17,1,0,0);
  fill(ink,"M-63 -56H-5V7H-41V35H-4V56H-65V-13H-29V-35H-63Z M4 -56H68V-35L38 56H11L44 -35H4Z");
  c.restore();
  fill("#13202e","M603 501Q688 390 790 364Q893 338 993 361Q1058 370 1238 507L608 511Z");
  c.save(); c.clip(canopy);
  rect(grad(0,339,25,520,"#bdd8c7","#316783","#09182e"),580,335,684,181);
  fill("#11253c","M791 485Q861 402 918 412L980 466 1204 430 1225 557 655 530Z");
  fill("#78becb87","M581 493L924 304 1060 321 757 482Z");
  fill("#fff5c166","M938 330L1021 344 866 439Z");
  fill("#cde5cc77","M1095 363L1290 492 1176 495 975 367Z");
  fill(ink,"M759 502L813 359 845 354 792 503Z");
  c.restore();
  line("#ffca85",4,"M1004 360Q1071 375 1248 492");
  fill(ink,"M1088 504L1074 456Q1075 444 1108 446L1146 467 1141 478 1105 476 1120 504Z");
  fill("#fe3c10","M1076 465L1075 451Q1080 439 1114 449L1149 466 1142 469Z");
  line("#ffac53",3,"M1077 450Q1086 441 1111 448");
  c.restore(); c.restore();
  return canvas.toDataURL("image/jpeg",0.97).split(",")[1];
}

async function generate(dir){
  fs.mkdirSync(dir);
  const browser=await chromium.launch({executablePath:process.env.CHROME_BIN});
  try {
    const page=await browser.newPage();
    for(let t=0;t<=48;t++){
      const n=poses.findIndex(([frame])=>frame>=t);
      const [a,x,y]=poses[Math.max(0,n-1)], [b,u,v]=poses[n];
      const ratio=t ? (t-a)/(b-a) : 0;
      const frame=await page.evaluate(paint,{
        t, dx:x+ratio*(u-x), dy:y+ratio*(v-y),
        shapes:layers.map(([, ,knots])=>geometry(knots,0,0))
      });
      fs.writeFileSync(path.join(dir,`coast_run.${1001+t}.jpg`),Buffer.from(frame,"base64"));
    }
    fs.writeFileSync(path.join(dir,"coast.roto"),JSON.stringify(project));
  } finally {await browser.close()}
}
if (!process.argv[2]) throw Error("Pass a new destination directory");
generate(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1});
