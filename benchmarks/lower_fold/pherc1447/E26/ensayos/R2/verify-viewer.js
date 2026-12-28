const fs = require("fs"),vm=require("vm");
const html=fs.readFileSync("merged/comparacion.html","utf8");
const script=html.split("<script>")[1].split("</script>")[0];
const nodes={};
const document={getElementById(id){
 return nodes[id]??={value:id==="lev"?"90":null,selectedIndex:0,items:[],add(obj){this.value??=obj.value;this.items.push(obj.value)},removeAttribute(){}}
}};
vm.runInNewContext(script,{document,Option:class {constructor(label,value){this.value=value}}});
let count=0;
for(let block of nodes.sel.items)for(let n of ["90","91"])for(let i of [0,1,2]){
 nodes.sel.value=block;nodes.lev.value=n;nodes.mode.selectedIndex=i;nodes.sel.onchange();
 if (!nodes.rows.innerHTML || nodes.rows.innerHTML.includes("undefined") || nodes.hint.textContent.includes("undefined"))throw Error(block);
 for(let id of ["a","b"]){if(!nodes[id].hidden && !nodes[id].src.startsWith("data:image/png;base64,iVBOR"))throw Error("image")}
 count++;
}
console.log("Validated viewer states", count);
