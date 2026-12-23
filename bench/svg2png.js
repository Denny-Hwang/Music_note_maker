const {Resvg}=require('@resvg/resvg-js');const fs=require('fs');
for(const f of process.argv.slice(2)){let s=fs.readFileSync(f,'utf8');
 const r=new Resvg(s,{fitTo:{mode:'width',value:1920},background:'white',font:{fontFiles:['/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'],loadSystemFonts:true,defaultFontFamily:'WenQuanYi Zen Hei'}});
 fs.writeFileSync(f.replace('.svg','.png'),r.render().asPng());fs.unlinkSync(f)}
