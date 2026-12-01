import {Presentation,PresentationFile} from 'file:///C:/Users/DELL/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
import fs from 'node:fs/promises';
const p=Presentation.create({slideSize:{width:1280,height:720}});
const dir='results/five_site_selected_policy_comparison';
const slides=[
['A2C','Advantage Actor–Critic','#008698','A2C 对同一批经验更新一次',['当前策略采集逐日措施','Critic 估计动作优势','按优势更新一次'],'PPO 多轮复用同一批经验，并用裁剪目标限制更新。','SY｜2014–2023 年均值',['策略','灌溉次数','灌溉 mm','产量 kg/ha'],[['PPO','6.9','198.0','10,111'],['A2C','12.7','235.5','10,254']],'SY 的入选 A2C 灌得更频繁，典型单次剂量为 15 mm。','Schulman et al. 2017 · Mnih et al. 2016','若小剂量补灌在多个时点反复得到正优势，A2C 就可能提高这类动作的概率。HL 和 LC 的入选 A2C 通常只灌两次，高频补灌集中在部分站点。'],
['SAC','Soft Actor–Critic','#B22A73','SAC 复用历史经验，训练时鼓励探索',['回放历史状态与动作','Critic 估计长期回报','Actor 平衡回报与策略熵'],'PPO 主要用近期经验。离散 SAC 可以反复利用历史经验，确定性评估选概率最高的合法动作。','FQ 2021｜同一季天气',['策略','灌溉 mm','施氮 kg/ha','产量 kg/ha'],[['PPO','45','120','7,463'],['SAC','0','80','7,481']],'FQ 多雨季零灌溉也能保产，LC 的 SAC 十年平均却比 Expert 减产约 43%。','Christodoulou 2019 · Discrete SAC','FQ 案例窗口降雨 846.1 mm。等待可以省去当日投入成本。若 Critic 低估补灌或施氮的后续收益，等待就可能连续排在投入之前。'],
['R3','Rewarded Region Replay','#23834C','R3 在 PPO 基础上重学高回报生育季',['按整季回报筛选轨迹','保留达到门槛的生育季','与常规 PPO 更新交替回放'],'常规 PPO 主要学习近期轨迹。R3 额外学习历史上取得较高回报的整季管理日程。','HL｜2014–2023 年均值',['策略','灌溉 mm','施氮 kg/ha','产量 kg/ha'],[['Expert','266','297','6,797'],['PPO','240','240','6,805'],['R3','207','84','6,848']],'HL 主要减氮，SY 主要节水（相比 Expert 少灌 46.43%，增产 2.50%）。','Li, Ma & Wang 2024 · Rewarded Region Replay','若少投或推迟投入仍能获得较高整季回报，这类日程就有更多机会被反复学习。HL 的 84 kg/ha 对应 seed 2、97,920 步，其他种子的减氮幅度较小。']
];
const rect=(s,x,y,w,h,fill='none')=>s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:'none',width:0}});
function t(s,str,x,y,w,h,size,color='#182F3B',bold=false){
 const q=rect(s,x,y,w,h);q.text=str;q.text.style={fontFamily:'Microsoft YaHei',fontSize:size,color,bold,verticalAlignment:'middle',insets:{left:0,right:0,top:0,bottom:0}};return q;
}
for(const [n,[alg,full,c,title,steps,ppo,site,heads,rows,take,ref,note]] of slides.entries()){
 const s=p.slides.add();s.background.fill='#F7FAFB';
 rect(s,52,40,9,38,c);t(s,alg+'  /  '+full,76,40,1100,38,22,c,true);
 t(s,title,52,98,1176,72,43,'#102735',true);rect(s,52,183,1176,2,'#CFDFE4');
 t(s,'算法怎样更新',52,204,500,45,24,c,true);t(s,site,635,204,570,45,24,c,true);
 steps.forEach((v,i)=>{rect(s,52,256+61*i,500,48,'#E8F0F2');t(s,(i+1)+'  '+v,68,256+61*i,464,48,24,'#102735',true);});
 t(s,ppo,52,447,500,90,21,'#374D57');
 heads.forEach((v,j)=>t(s,v,635+145*j,256,138,45,18,'#374D57',true));
 rows.forEach((r,i)=>{const last=i===rows.length-1;rect(s,625,308+60*i,597,52,last?'#DCECEF':'#EEF3F5');r.forEach((v,j)=>t(s,v,635+145*j,308+60*i,138,52,23,last?c:'#102735',last));});
 rect(s,52,566,1176,67,'#E3EEF0');t(s,take,69,570,1140,59,23,'#102735',true);
 t(s,ref+'  |  本项目入选策略回放',52,652,1120,30,15,'#48636E');t(s,String(n+1),1193,652,33,30,16,c,true);
 if(s.speakerNotes?.textFrame?.setText)s.speakerNotes.textFrame.setText(note);
}
const f=await PresentationFile.exportPptx(p);
await f.save(dir+'/PPO对照_SAC_A2C_R3_组会三页.pptx');
await fs.writeFile(dir+'/PPO对照_三页讲稿.md',slides.map(d=>'## '+d[0]+'\n\n'+d[11]).join('\n\n'),'utf8');
for(let i=0;i<3;i++){
 const b=await p.export({slide:p.slides.items[i],format:'png',scale:.65});
 await fs.writeFile(dir+'/rl_slide_preview_'+(i+1)+'.png',new Uint8Array(await b.arrayBuffer()));
}

