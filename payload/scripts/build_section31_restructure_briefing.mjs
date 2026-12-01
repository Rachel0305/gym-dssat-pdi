import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "file:///C:/Users/DELL/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";

const root = process.cwd();
const out = path.join(root, "results/section31_revision_20261102");
const build = path.join(root, ".section31_pptx_build");
const finalPath = path.join(root, "docs/2026-11-02_section31_results_restructure.pptx");
if (await fs.stat(finalPath).then(() => true).catch(() => false)) throw new Error(`Refusing to overwrite ${finalPath}`);
await fs.mkdir(build, {recursive:true});
const p = Presentation.create({slideSize:{width:1280,height:720}});
const navy = "#173B57", ink = "#253746", muted = "#667784", pale = "#EEF3F6";
function text(slide, x,y,w,h, value, size=26, color=ink, bold=false) {
  const s=slide.shapes.add({geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:{style:"solid",fill:"none",width:0}});
  s.text=value; s.text.style={fontFamily:"Arial",fontSize:size,color,bold}; return s;
}
function slideBase(title, subtitle="") {
 const s=p.slides.add(); s.background.fill="#FFFFFF";
 text(s,54,32,1170,54,title,34,navy,true);
 if(subtitle) text(s,56,89,1165,38,subtitle,17,muted,false);
 return s;
}
function notes(slide, body){slide.speakerNotes.text=body;}
function addTable(slide, values, x,y,w,h, widths) {
 const table=slide.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnWidths:widths});
 table.cells.block({row:0,column:0,rowCount:1,columnCount:values[0].length}).assign({fill:navy,textStyle:{fontSize:18,bold:true,color:"#FFFFFF",fontFamily:"Arial"}});
 table.cells.block({row:1,column:0,rowCount:values.length-1,columnCount:values[0].length}).assign({fill:"#F4F7F9",textStyle:{fontSize:18,color:ink,fontFamily:"Arial"}});
 table.borders.assign({style:"solid",fill:"#D2DCE3",width:1});
 return table;
}
const s1=slideBase("Results 3.1｜PPO水氮管理的多站点表现","证据范围：五站历史天气组、每站8个100K seed、2014—2023年评价")
text(s1,82,180,1100,155,"PPO与传统参照的产量—资源权衡因站点而异。\n现有结果支持报告站点差异与候选策略覆盖，\n不支持“所有站点均稳定优于基线”的总括结论。",32,ink,true);
text(s1,88,440,1085,92,"SY、HL、FQ：全seed平均产量略低且资源投入减少；LC：产量略高但灌溉更多；YC：平均产量明显低于参照。",23,muted,false);
text(s1,88,605,1080,34,"先看全seed表现，再看候选覆盖与实际操作特征。",19,navy,true);
notes(s1,"数据来源：results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv；results/section31_primary_reference_20261101/frozen_primary_reference_means.csv。比较为描述性。没有新增训练或DSSAT模拟。");

const siteRows=[
 ["站点","参照","产量变化","灌溉变化","施氮变化"],
 ["SY","Expert","−2.75%","−35.0%","−31.1%"],
 ["HL","Expert","−2.42%","−31.0%","−31.7%"],
 ["LC","Farmer template","+1.40%","+36.6%","−34.0%"],
 ["YC","Expert","−19.81%","−52.5%","−55.1%"],
 ["FQ","Expert","−2.40%","−48.8%","−44.1%"],
];
const s2=slideBase("全seed平均表现｜产量与资源投入","相对每站冻结主参照的变化；每站均值基于8个独立训练seed");
addTable(s2,siteRows,70,165,1140,390,[120,250,220,260,260]);
text(s2,76,594,1124,58,"负的资源变化表示投入减少；减产同时发生时，不能仅凭资源减少称为管理优势。",19,muted,false);
notes(s2,"来源：POLICY results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv；references results/section31_primary_reference_20261101/frozen_primary_reference_means.csv。相对变化按各站8个seed均值计算。FQ跨来源四基线比较存在2018数据差异，需谨慎解读。");

const candRows=[["站点","增产候选","N3保产节资","去重候选"],["SY","1/8","4/8","5/8"],["HL","0/8","3/8","3/8"],["LC","6/8","0/8","6/8"],["YC","0/8","0/8","0/8"],["FQ","0/8","4/8","4/8"]];
const s3=slideBase("候选策略覆盖｜不同站点呈现不同优势类型","这些门槛为查看结果后的探索性筛选，不能解释为预先确定的成功率");
addTable(s3,candRows,86,157,1108,390,[180,300,360,268]);
text(s3,90,570,1100,68,"增产：产量≥参照101%。N3：产量≥95%、水氮投入均不增加、至少一项投入减少≥10%，小灌占比≤2/3且灌溉频率≤专家方案1.5倍。",18,ink,false);
notes(s3,"来源：同上全seed注册表和 results/section31_revision_20261102/table2_exploratory_candidate_counts.csv。筛选定义见 results/section31_revision_20261102/table2_exploratory_candidate_counts.md。候选筛选为事后探索统计，不是统计学非劣效检验、预注册成功率或田间验证。");

const s4=slideBase("代表策略的逐年操作日历","每个点表示日志中的正向执行动作；点大小随单次剂量变化");
s4.images.add({blob:new Uint8Array(await fs.readFile(path.join(out,"figure1_management_calendar.png"))),contentType:"image/png",alt:"SY、HL、LC、FQ候选代表策略与YC限制面板的逐年灌溉和施氮操作日历",fit:"contain",position:{left:40,top:125,width:1200,height:545}});
notes(s4,"来源：results/section31_revision_20261102/figure1_management_calendar.png；输入为四个代表策略已保存的daily_outputs逐年日志。代表策略选择规则及FQ 2018日历限制见 results/section31_revision_20261102/management_log_source_audit.csv 和 analysis_audit_report.md。图中FQ 2018只描述操作日期，不代表产量有效。");

const s5=slideBase("产量—投入组合｜按站点识别不同权衡","论文图2保留全部40个seed；PPT用文字概括读图重点");
text(s5,78,170,1110,86,"每个点代表一个正式100K seed；同一seed在产量—灌溉与产量—施氮面板保持对应。空心圈表示通过N3探索性筛选，红星表示本站冻结主参照。",23,ink,true);
text(s5,78,330,1110,96,"LC的6/8个策略达到增产筛选线，但这些策略同时使用更多灌溉。SY、HL、FQ出现保产节资候选；其全seed平均产量仍比Expert参照低约2%–3%。",22,ink,false);
text(s5,78,492,1110,88,"YC八个100K策略均低于Expert参照产量，且没有通过两类探索筛选。五站结果显示候选类型和投入权衡具有明显站点差异。",22,muted,false);
notes(s5,"读图依据：results/section31_revision_20261102/figure2_yield_resource_tradeoffs_caption_zh.md、table2_exploratory_candidate_counts.csv、table1_site_mean_changes.csv。完整论文图2单独提供；图中所有正式100K seed均保留。");
const s6=slideBase("逐年产量差异｜训练策略间和年份间波动","全40个固定100K策略相对本站冻结参照的年产量差；浅线为单个seed，粗线为中位数和均值");
s6.images.add({blob:new Uint8Array(await fs.readFile(path.join(out,"figureS1_annual_yield_difference.png"))),contentType:"image/png",alt:"五站全部40个历史天气PPO seed相对本站参照的逐年产量差异",fit:"contain",position:{left:45,top:125,width:1190,height:545}});
notes(s6,"来源：results/section31_primary_reference_20261101/annual_yield_difference_all_40_seeds.csv；按现存脚本重新绘图。每条细线代表一个seed，粗实线为seed中位数，虚线为均值。年度点不是额外独立训练重复。");

const s7=slideBase("结果边界｜候选通过不等于管理策略已验证","操作日志审查补充了筛选表之外的策略行为信息");
text(s7,80,150,1110,100,"SY seed3平均每年灌溉10.3次，其中约60%事件≤15 mm；显示频繁小剂量灌溉仍是候选策略的管理边界。",24,ink,true);
text(s7,80,295,1110,100,"FQ seed2每年在DAP 1执行一次45 mm灌溉并同时施氮40 kg N ha⁻¹；十年操作序列相同。",23,ink,false);
text(s7,80,425,1110,120,"FQ 2018逐日日志的最终籽粒记录为0，与策略汇总不闭合；图上仅保留动作日期。YC固定100K下没有策略通过两类探索筛选，且当前归档未找到匹配的100K逐日动作日志。",20,muted,false);
text(s7,80,556,1110,38,"YC seed4 75K另列探索：产量7840.1 kg ha⁻¹、灌溉135 mm、施氮240 kg N ha⁻¹；不计入100K筛选。",17,muted,false);
text(s7,80,612,1110,38,"动作记录与同日胁迫指标仅作并列描述，不证明因果机制或部署有效性。",18,navy,true);
notes(s7,"来源：representative_management_behavior_summary.csv、representative_management_annual_summary.csv、management_log_source_audit.csv。候选筛选和操作日志都仅用于当前模拟证据，不支持因果或田间效能声明。");

for (const [i, slide] of p.slides.items.entries()) {
  const blob=await p.export({slide,format:"png",scale:1});
  await fs.writeFile(path.join(build,`slide-${String(i+1).padStart(2,"0")}.png`),new Uint8Array(await blob.arrayBuffer()));
}
const draft=path.join(build,"section31_results_restructure_draft_v9.pptx");
await (await PresentationFile.exportPptx(p)).save(draft);
process.env.RUNTIME_NODE_MODULES="C:/Users/DELL/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules";
const skillDir="C:/Users/DELL/.codex/plugins/cache/openai-primary-runtime/presentations/26.1026.10807/skills/presentations";
const {finalizePresentation}=await import(pathToFileURL(path.join(skillDir,"container_tools/artifact_tool_utils.mjs")).href);
const validation=await finalizePresentation({
 workspaceDir:root,candidatePath:draft,finalPath,
 pythonExecutable:"C:/Users/DELL/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe",
 integrityValidatorPath:path.join(skillDir,"container_tools/inspect_presentation_package_integrity.py"),
 layoutValidatorPath:path.join(skillDir,"container_tools/inspect_presentation_layout_geometry.py"),
 layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-bullet-geometry","--validate-heading-fit","--require-native-table-slide","2","--require-native-table-slide","3"],
 explicitTotalSlideCount:7,requiredNativeTableOwnerSlides:[2,3],requiredNativeChartOwnerSlides:[],
 fontPolicy:{basis:"design",families:["Aptos"]},
 verifyArtifactToolImport:true,
 receiptPath:path.join(build,"section31_results_restructure_v4.validation.json"),
});
console.log(JSON.stringify({finalPath,validation,slides:p.slides.items.length},null,2));
