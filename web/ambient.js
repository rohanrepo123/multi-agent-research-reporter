/* Original amber light field inspired by the supplied visual reference. */
(() => {
  const canvas = document.getElementById('ambient');
  const ctx = canvas.getContext('2d');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let width, height, frame;
  const lights = Array.from({length:65},(_,i)=>({x:(Math.sin(i*127.1)*43758.5)%1,y:(Math.cos(i*73.4)*1538.3)%1,r:4+(i%9)*3,s:.2+(i%5)*.15}));
  function draw(time=0){
    ctx.clearRect(0,0,width,height);
    const glow=ctx.createRadialGradient(width*.7,height*.7,0,width*.7,height*.7,width*.65);
    glow.addColorStop(0,'#604017');glow.addColorStop(.5,'#1e1b0e');glow.addColorStop(1,'#080b0b');
    ctx.fillStyle=glow;ctx.fillRect(0,0,width,height);
    for(const p of lights){
      const x=Math.abs(p.x)*width+Math.sin(time*.00015*p.s+p.r)*25;
      const y=height*(.35+Math.abs(p.y)*.65)+Math.cos(time*.0002*p.s)*20;
      const g=ctx.createRadialGradient(x,y,0,x,y,p.r*3);
      g.addColorStop(0,'#ffce8060');g.addColorStop(.2,'#d99a3e30');g.addColorStop(1,'#be792000');
      ctx.fillStyle=g;ctx.beginPath();ctx.arc(x,y,p.r*3,0,Math.PI*2);ctx.fill();
    }
    if(!reduced.matches&&!document.hidden)frame=requestAnimationFrame(draw);
  }
  function resize(){cancelAnimationFrame(frame);width=innerWidth;height=innerHeight;const ratio=Math.min(devicePixelRatio,1.5);canvas.width=width*ratio;canvas.height=height*ratio;ctx.setTransform(ratio,0,0,ratio,0,0);draw();}
  addEventListener('resize',resize);reduced.addEventListener('change',resize);document.addEventListener('visibilitychange',resize);resize();
})();
