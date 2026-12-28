const fs=require('fs'),vm=require('vm');
const code=fs.readFileSync("capas.html","utf8").split("<script>")[1].split("</script>")[0],nodes={};
const ctx={drawImage(){},fillRect(){},beginPath(){},arc(){},stroke(){}};
const document={getElementById(k){return nodes[k]??={value:"CD90",checked:true,getContext(){return ctx},getBoundingClientRect(){return {left:0,top:0,width:this.width,height:this.height}}}}};
class Image{set src(s){const b=Buffer.from(s.split(',')[1],"base64");this.width=b.readUInt32BE(16);this.height=b.readUInt32BE(20);this.onload()}}
vm.runInNewContext(code,{document,Image});
for(let k of ['AB90','CD90','AB91','CD91']){
  nodes.choice.value=k;nodes.choice.onchange();
  const peak=nodes.span.textContent;
  nodes.next.onclick();nodes.mask.checked=false;nodes.mask.onchange();
  nodes.image.onclick({clientX:55,clientY:45});nodes.max.onclick();
  if(!nodes.list.innerHTML.includes('<td>')||peak!==nodes.span.textContent||peak.includes('NaN'))throw Error(k);
  console.log(k,peak)
}
nodes.case.onclick();
if (!nodes.key.textContent.includes('134') || !nodes.list.innerHTML.includes('59182') || !nodes.list.innerHTML.includes('54606'))throw Error('case');
console.log(nodes.key.textContent)
