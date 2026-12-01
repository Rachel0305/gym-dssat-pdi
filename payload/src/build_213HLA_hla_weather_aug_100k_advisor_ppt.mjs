import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Presentation, PresentationFile } from "file:///C:/Users/DELL/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";

const __filename = fileURLToPath(import.meta.url);
const ROOT = process.env.PROJECT_ROOT
  ? path.resolve(process.env.PROJECT_ROOT)
  : path.resolve(path.dirname(__filename), "..");
const RESULT_DIR = path.join(ROOT, "benchmark_results", "212HLA_hla_fixed_width_100k_diagnostics");
const PPT_DIR = path.join(RESULT_DIR, "ppt");
const INTERNAL_RENDER_DIR = path.join(PPT_DIR, "artifact_rendered");
const FINAL_PPTX = path.join(PPT_DIR, "2026-08-24_HLA_10y6_weather_augmentation_100K_advisor_report_with_generation_detail.pptx");
const MONTAGE = path.join(PPT_DIR, "2026-08-24_HLA_10y6_weather_augmentation_100K_with_generation_detail_artifact_montage.webp");

const C = {
  navy: "17324D",
  blue: "2C6E9E",
  teal: "2C8C87",
  orange: "C96A3D",
  red: "B54B4B",
  dark: "102633",
  gray: "617483",
  line: "CAD5DD",
  light: "F3F6F8",
  paleBlue: "E8F1F7",
  paleTeal: "E7F3F1",
  paleOrange: "F8EEE8",
  paleRed: "F6EAEA",
  white: "FFFFFF",
  black: "111111",
};

const checkpointRows = [
  { step: "10K", yield: 6822.3, wp: 1.502, pfp: 28.43, irrigation: 228, nitrogen: 240, signatures: 10, noop: 0.933 },
  { step: "25K", yield: 6833.6, wp: 1.445, pfp: 28.47, irrigation: 240, nitrogen: 240, signatures: 1, noop: 0.888 },
  { step: "50K", yield: 6482.7, wp: 1.460, pfp: 33.24, irrigation: 102, nitrogen: 196, signatures: 2, noop: 0.980 },
  { step: "75K", yield: 5586.3, wp: 1.346, pfp: 46.55, irrigation: 45, nitrogen: 120, signatures: 1, noop: 0.993 },
  { step: "100K", yield: 6840.5, wp: 1.489, pfp: 28.50, irrigation: 240, nitrogen: 240, signatures: 6, noop: 0.874 },
];

const phaseRows = [
  ["0–10K", "0.459", "21.7%", "0.000024", "0.918", "451.6"],
  ["10–25K", "0.533", "18.3%", "0.000033", "0.916", "563.2"],
  ["25–50K", "0.631", "24.1%", "0.000041", "0.916", "749.6"],
  ["50–75K", "0.665", "19.7%", "0.000164", "0.919", "935.5"],
  ["75–100K", "0.753", "18.3%", "0.000122", "0.918", "1122.6"],
];

function shape(slide, left, top, width, height, fill, lineFill = fill, geometry = "rect") {
  return slide.shapes.add({
    geometry,
    position: { left, top, width, height },
    fill,
    line: { style: "solid", fill: lineFill, width: 1 },
  });
}

function textBox(slide, text, left, top, width, height, fontSize = 20, color = C.dark, bold = false, fill = "none") {
  const box = slide.shapes.add({
    geometry: "textbox",
    position: { left, top, width, height },
    fill,
    line: { style: "solid", fill: "none", width: 0 },
  });
  box.text = text;
  box.text.style = { fontSize, color, bold };
  return box;
}

function hline(slide, left, top, width, color = C.line, height = 2) {
  return shape(slide, left, top, width, height, color, color);
}

function addHeader(slide, title, kicker, page) {
  textBox(slide, kicker.toUpperCase(), 48, 24, 440, 20, 12, C.blue, true);
  textBox(slide, title, 48, 48, 1135, 46, 29, C.navy, true);
  textBox(slide, String(page).padStart(2, "0"), 1190, 28, 42, 24, 12, C.gray, true);
  hline(slide, 48, 99, 1184, C.line, 2);
}

function addFooter(slide, label) {
  hline(slide, 48, 680, 1184, C.line, 1);
  textBox(slide, label, 48, 689, 1000, 18, 10, C.gray, false);
  textBox(slide, "HLA · 2026-08-24", 1070, 689, 162, 18, 10, C.gray, true);
}

function addNotes(slide, sources, talkTrack = "") {
  const note = [
    talkTrack,
    "",
    "Sources:",
    ...sources.map((s) => "- " + s),
  ].join("\n");
  slide.speakerNotes.textFrame.setText(note);
  slide.speakerNotes.setVisible(true);
}

function addCard(slide, left, top, width, height, accent, label, value, body) {
  shape(slide, left, top, width, height, C.white, C.line);
  shape(slide, left, top, 8, height, accent, accent);
  textBox(slide, label, left + 24, top + 18, width - 40, 20, 12, accent, true);
  textBox(slide, value, left + 24, top + 48, width - 40, 48, 31, C.navy, true);
  textBox(slide, body, left + 24, top + 108, width - 44, height - 124, 17, C.dark, false);
}

function addPill(slide, text, left, top, width, fill, color = C.dark) {
  shape(slide, left, top, width, 30, fill, fill);
  textBox(slide, text, left + 9, top + 6, width - 18, 18, 12, color, true);
}

function addTable(slide, values, left, top, width, height, fontSize = 15, headerFill = C.navy) {
  const table = slide.tables.add({
    rows: values.length,
    columns: values[0].length,
    left,
    top,
    width,
    height,
    values,
  });
  table.borders.assign({ style: "solid", fill: C.line, width: 1 });
  for (let r = 0; r < values.length; r++) {
    for (let c = 0; c < values[0].length; c++) {
      const cell = table.getCell(r, c);
      cell.text.style = {
        fontSize: r === 0 ? fontSize - 1 : fontSize,
        color: r === 0 ? C.white : C.dark,
        bold: r === 0,
      };
      cell.fill = r === 0 ? headerFill : (r % 2 === 0 ? C.light : C.white);
    }
  }
  return table;
}

async function writeBlob(file, blob) {
  await fs.writeFile(file, new Uint8Array(await blob.arrayBuffer()));
}

async function main() {
  await fs.mkdir(PPT_DIR, { recursive: true });
  await fs.mkdir(INTERNAL_RENDER_DIR, { recursive: true });

  const pres = Presentation.create({ slideSize: { width: 1280, height: 720 } });

  // 1. Cover
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    shape(slide, 0, 0, 26, 720, C.teal, C.teal);
    textBox(slide, "HLA / WEATHER AUGMENTATION / PPO", 70, 74, 650, 26, 14, C.blue, true);
    textBox(slide, "十年×六天气情景增强\nPPO 100K 完整探索", 70, 126, 700, 150, 47, C.navy, true);
    textBox(slide, "目的：证明增强流程可追溯，同时从 checkpoint 与训练过程指标定位 HLA 策略固定、坍缩和恢复。", 72, 315, 680, 82, 22, C.dark, false);
    addPill(slide, "同一训练框架", 72, 430, 134, C.paleBlue, C.blue);
    addPill(slide, "仅增强训练天气", 218, 430, 156, C.paleTeal, C.teal);
    addPill(slide, "验证集冻结", 386, 430, 120, C.paleOrange, C.orange);
    shape(slide, 822, 86, 350, 490, C.navy, C.navy);
    textBox(slide, "FORMAL RUN", 858, 128, 260, 22, 13, "A9C8DC", true);
    textBox(slide, "100K", 852, 176, 270, 90, 62, C.white, true);
    textBox(slide, "60 / 60", 858, 304, 240, 56, 38, C.white, true);
    textBox(slide, "训练情景全部覆盖", 858, 363, 245, 30, 17, "DCE8EF", false);
    hline(slide, 858, 420, 250, "63849A", 2);
    textBox(slide, "核心结论", 858, 450, 240, 22, 13, "A9C8DC", true);
    textBox(slide, "能恢复，\n但尚未全面越过旧前沿", 858, 482, 250, 72, 23, C.white, true);
    textBox(slide, "2026-08-24 · 导师汇报", 72, 642, 360, 22, 15, C.gray, false);
    addNotes(slide, [
      "docs/2026-08-24_HLA_10y6_weather_augmentation_100K_exploration_summary.md",
      "benchmark_results/210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo/210HLA_formal_result.json",
    ], "开场先说明本次不是只展示一个最终数字，而是完整展示增强、格式故障、修复、门槛、100K 与过程诊断。");
  }

  // 2. Answer first
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "先给导师的答案：可以训出可用策略，但证据必须分层", "Executive answer", 2);
    addCard(slide, 50, 130, 365, 430, C.teal, "可用性", "YES", "修复后的增强数据上，10K 有 10/10 种验证动作序列；100K 有 6/10。HLA 不再只能得到固定模板。");
    addCard(slide, 458, 130, 365, 430, C.blue, "长训练", "RECOVERY", "75K 产量降到 5586.3、动作序列仅 1 种；100K 恢复到 6840.5 与 6 种动作序列。训练轨迹非单调。");
    addCard(slide, 866, 130, 365, 430, C.orange, "改进边界", "NOT YET", "100K 回到 I240/N240；旧 25K 仍是略优资源—产量前沿。增强有效，不等于已全面优于旧模型。");
    shape(slide, 50, 586, 1181, 70, C.paleBlue, C.paleBlue);
    textBox(slide, "汇报口径：我们证明了 HLA 可训练、会坍缩、也能恢复；下一步用 HLA 自己的中间指标做站点专属 reward 与 checkpoint 门槛。", 72, 605, 1135, 36, 19, C.navy, true);
    addFooter(slide, "结论依据：210HLA formal + 211HLA exact replay + 212HLA diagnostics");
    addNotes(slide, [
      "docs/212HLA_hla_fixed_width_100k_diagnostics_record.md",
      "benchmark_results/212HLA_hla_fixed_width_100k_diagnostics/212HLA_result.json",
    ], "强调三层结论：可用、恢复、尚未越过旧前沿。");
  }

  // 3. Fair comparison contract
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "公平比较：旧 HLA 与新实验只差训练天气", "Comparison contract", 3);
    shape(slide, 58, 132, 474, 472, C.light, C.line);
    textBox(slide, "旧未增强 HLA", 86, 157, 400, 34, 25, C.navy, true);
    textBox(slide, "训练：2004–2013，10 年\n验证：2014–2023，10 年\nlowIC 输入\n16 动作 I×N 网格\nMaskablePPO，seed=0\n原始观测、原奖励、安全约束", 87, 218, 395, 268, 20, C.dark, false);
    addPill(slide, "054_00", 87, 525, 92, C.paleBlue, C.blue);
    shape(slide, 747, 132, 474, 472, C.paleTeal, C.teal);
    textBox(slide, "修复后增强 HLA", 776, 157, 400, 34, 25, C.navy, true);
    textBox(slide, "训练：10 年×6 情景=60\n验证：同一 2014–2023\n同一 lowIC 输入\n同一 16 动作网格\n同一 MaskablePPO、seed\n同一观测、奖励、安全约束", 777, 218, 395, 268, 20, C.dark, false);
    addPill(slide, "210HLA", 777, 525, 108, C.white, C.teal);
    shape(slide, 552, 260, 176, 142, C.navy, C.navy);
    textBox(slide, "唯一变量", 578, 278, 124, 22, 13, "B8CAD6", true);
    textBox(slide, "训练天气增强", 567, 326, 146, 32, 21, C.white, true);
    addFooter(slide, "验证文件哈希不变；本轮未同时修改 reward 或动作空间");
    addNotes(slide, [
      "configs/210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo.json",
      "benchmark_results/054_00_hla_lowIC_expanded_action_maskableppo",
      "docs/210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo_record.md",
    ], "这页用于回答“是否还是同一套框架”：是；只改变训练天气覆盖。");
  }

  // 4. Augmentation design
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "增强设计：10 个源年份 × 6 个天气情景 = 60 个训练环境", "Data augmentation", 4);
    const years = ["04", "05", "06", "07", "08", "09", "10", "11", "12", "13"];
    const variants = [
      ["original", C.blue],
      ["early_dry ×0.5", C.orange],
      ["mid_dry ×0.5", C.orange],
      ["late_dry ×0.5", C.orange],
      ["early_wet ×1.5", C.teal],
      ["mid_wet ×1.5", C.teal],
    ];
    textBox(slide, "源年", 60, 130, 120, 22, 13, C.gray, true);
    years.forEach((y, i) => textBox(slide, y, 278 + i * 72, 130, 38, 22, 13, C.gray, true));
    variants.forEach((v, r) => {
      textBox(slide, v[0], 60, 176 + r * 58, 190, 26, 15, C.dark, r === 0);
      years.forEach((_, i) => {
        shape(slide, 278 + i * 72, 176 + r * 58, 22, 22, v[1], v[1], "ellipse");
      });
    });
    shape(slide, 1015, 132, 205, 390, C.light, C.line);
    textBox(slide, "扰动范围", 1040, 157, 150, 24, 15, C.blue, true);
    textBox(slide, "只改分阶段降雨\n\n不改温度、辐射\n不改土壤、品种\n不改验证天气\n不改奖励函数", 1040, 202, 154, 220, 18, C.dark, false);
    shape(slide, 60, 548, 1160, 95, C.paleBlue, C.paleBlue);
    textBox(slide, "采样修正", 82, 568, 100, 22, 13, C.blue, true);
    textBox(slide, "v1 naive 2K 覆盖不足 → 改为按源年与情景平衡采样；正式 100K 中 60/60 情景各启动 11–12 次。", 190, 565, 1005, 48, 19, C.navy, true);
    addFooter(slide, "生成器：src/build_208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width.py");
    addNotes(slide, [
      "configs/208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width.json",
      "docs/208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width_record.md",
      "DSSAT_auto_validation/hla_lowIC_weather_scenario_bank_208_v2_fixed_width",
    ], "矩阵中每个圆点代表一个可单独启动的训练情景。");
  }

  // 5. Generation rule detail
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "每个源年份如何生成另外五种天气？", "Generation rule", 5);
    shape(slide, 58, 126, 530, 424, C.light, C.line);
    textBox(slide, "以每个源年份的原始 .WTH 为母本", 84, 151, 470, 28, 22, C.navy, true);
    const steps = [
      ["01", "固定种植日", "planting DOY = 125"],
      ["02", "划分生育窗口", "DAP 1–30 / 31–60 / 61–90"],
      ["03", "逐日读取天气", "DATE、SRAD、TMAX、TMIN、RAIN"],
      ["04", "只扰动降雨", "窗口内 RAIN ×0.5 或 ×1.5"],
      ["05", "写入独立伪年份", "1950–1999；原始文件不覆盖"],
    ];
    steps.forEach((s, i) => {
      const y = 206 + i * 61;
      shape(slide, 84, y, 34, 34, i === 3 ? C.orange : C.blue, i === 3 ? C.orange : C.blue, "ellipse");
      textBox(slide, s[0], 92, y + 9, 20, 16, 11, C.white, true);
      textBox(slide, s[1], 140, y + 1, 150, 22, 16, C.navy, true);
      textBox(slide, s[2], 298, y + 1, 252, 22, 16, C.dark, false);
      if (i < steps.length - 1) shape(slide, 100, y + 35, 2, 25, C.line, C.line);
    });
    shape(slide, 626, 126, 594, 424, C.paleBlue, C.blue);
    textBox(slide, "逐日变换规则", 654, 151, 240, 28, 22, C.navy, true);
    shape(slide, 654, 198, 538, 88, C.navy, C.navy);
    textBox(slide, "RAIN′(d) = RAIN(d) × m\n仅当 d 落在指定 DAP 窗口；否则 RAIN′(d)=RAIN(d)", 680, 214, 490, 56, 18, C.white, true);
    textBox(slide, "其中 m=0.5（dry）或 1.5（wet）\nSRAD、TMAX、TMIN 和窗口外 RAIN 原样保留", 654, 309, 520, 52, 17, C.dark, false);
    const variantRows = [
      ["变体", "窗口", "m"],
      ["early_dry", "DAP 1–30", "0.5"],
      ["mid_dry", "DAP 31–60", "0.5"],
      ["late_dry", "DAP 61–90", "0.5"],
      ["early_wet", "DAP 1–30", "1.5"],
      ["mid_wet", "DAP 31–60", "1.5"],
    ];
    addTable(slide, variantRows, 654, 381, 538, 160, 13, C.navy);
    shape(slide, 58, 574, 1162, 68, C.paleTeal, C.paleTeal);
    textBox(slide, "不变项", 82, 596, 78, 20, 13, C.teal, true);
    textBox(slide, "original 情景、验证 2014–2023 天气、温度/辐射、土壤/品种、奖励函数；并强制 WTH 数据行 31 字符。", 176, 590, 1015, 36, 17, C.navy, true);
    addFooter(slide, "代码：src/build_208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width.py · 配置：configs/208HLA_*.json");
    addNotes(slide, [
      "src/build_208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width.py",
      "configs/208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width.json",
      "benchmark_results/208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width/208HLA_weather_scenario_manifest.csv",
    ], "这页给出可复现的逐日生成算法：每个源年份不是随机抽一条天气，而是从该年份原始 WTH 逐日复制，仅在指定 DAP 窗口按倍数改变 RAIN。");
  }

  // 6. Root cause
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "第一版 100K 为什么无效：DSSAT 固定宽度天气格式写错", "Failure → diagnosis → fix", 6);
    addPill(slide, "v1 · INVALID", 60, 132, 118, C.paleRed, C.red);
    textBox(slide, "DATE | SRAD | TMAX | TMIN | RAIN", 60, 180, 480, 32, 21, C.dark, true);
    shape(slide, 60, 229, 490, 74, C.paleRed, C.red);
    textBox(slide, "字段宽 7 → 整行 35 字符", 82, 248, 445, 32, 24, C.red, true);
    addPill(slide, "v2 · FIXED", 60, 337, 118, C.paleTeal, C.teal);
    textBox(slide, "DATE |SRAD |TMAX |TMIN |RAIN", 60, 385, 480, 32, 21, C.dark, true);
    shape(slide, 60, 434, 490, 74, C.paleTeal, C.teal);
    textBox(slide, "字段宽 6 → 整行 31 字符", 82, 453, 445, 32, 24, C.teal, true);
    shape(slide, 620, 132, 600, 376, C.light, C.line);
    textBox(slide, "物理证据链", 650, 158, 260, 28, 21, C.navy, true);
    textBox(slide, "1  v1 五个增强变体 mean reward 全为负\n2  DSSAT 日志出现异常低雨、延迟开花、不成熟\n3  同一气象克隆到其他年份仍正常成熟\n4  v2 六变体全部成熟、正产量、响应可检测", 650, 210, 525, 208, 19, C.dark, false);
    shape(slide, 650, 438, 525, 48, C.navy, C.navy);
    textBox(slide, "根因是文件格式，不是 PPO 或年份边界", 674, 450, 475, 24, 18, C.white, true);
    shape(slide, 60, 550, 1160, 90, C.paleOrange, C.paleOrange);
    textBox(slide, "汇报边界", 82, 570, 100, 22, 13, C.orange, true);
    textBox(slide, "204HLA 100K 只作为工程诊断案例保留，不能进入增强效果比较；有效结论只使用 208–212HLA。", 190, 567, 1008, 50, 19, C.dark, true);
    addFooter(slide, "关键检查：数据行长度 31 vs 35；207HLA 排除伪年份边界");
    addNotes(slide, [
      "docs/205HLA_hla_weather_aug_100k_diagnostics_record.md",
      "docs/207HLA_hla_lowIC_year_boundary_parity_probe_record.md",
      "docs/208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width_record.md",
    ], "主动讲失败有助于说明我们不是只挑好结果，而是完成了格式层到物理层的追踪。");
  }

  // 7. Evidence pipeline
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "完整证据链：每一步都有代码、配置、日志与机器结果", "Reproducible pipeline", 7);
    const nodes = [
      ["202", "v1 数据", C.red],
      ["206–207", "复现与排因", C.orange],
      ["208", "v2 修复", C.teal],
      ["209", "物理门槛", C.teal],
      ["210", "2K + 100K", C.blue],
      ["211", "精确 WP_ET", C.blue],
      ["212", "综合诊断", C.navy],
    ];
    nodes.forEach((n, i) => {
      const x = 48 + i * 173;
      shape(slide, x, 155, 145, 112, i < 2 ? (i === 0 ? C.paleRed : C.paleOrange) : C.light, n[2]);
      textBox(slide, n[0], x + 16, 172, 115, 28, 22, n[2], true);
      textBox(slide, n[1], x + 16, 215, 115, 28, 15, C.dark, true);
      if (i < nodes.length - 1) {
        shape(slide, x + 147, 207, 23, 3, C.line, C.line);
      }
    });
    const rows = [
      ["层级", "核心文件", "主要输出"],
      ["数据", "build_208HLA_*.py", "60 情景输入 + 审计 JSON"],
      ["物理", "audit_209HLA_*.py", "六次 DSSAT replay + gate"],
      ["训练", "run_210HLA_*.py", "CSV / JSONL / checkpoints"],
      ["指标", "run_211HLA_*.py", "Summary.OUT / ETCP"],
      ["诊断", "analyze_212HLA_*.py", "对比表 / 阶段表 / record"],
    ];
    addTable(slide, rows, 60, 320, 1160, 290, 16, C.navy);
    addFooter(slide, "总记录：docs/2026-08-24_HLA_10y6_weather_augmentation_100K_exploration_summary.md");
    addNotes(slide, [
      "docs/2026-08-24_HLA_10y6_weather_augmentation_100K_exploration_summary.md",
      "src/build_208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width.py",
      "src/audit_209HLA_hla_lowIC_v2_weather_physical_gate.py",
      "src/run_210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo.py",
      "src/run_211HLA_hla_v2_exact_wp_et_replays.py",
      "src/analyze_212HLA_hla_fixed_width_100k_diagnostics.py",
    ], "所有文件均使用任务号串联，现场可以直接定位。");
  }

  // 8. Gates
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "正式训练前的四道门槛：先证明数据真实，再花 100K 算力", "Quality gates", 8);
    const gates = [
      ["01", "文件审计", "60 train / 10 validation\n验证哈希 0 mismatch", C.teal],
      ["02", "DSSAT 物理门槛", "6/6 完成与成熟\n降雨日志误差 ≤2 mm", C.teal],
      ["03", "2K smoke", "10/10 源年、6/6 变体\n9 种验证动作序列", C.blue],
      ["04", "100K 正式", "60/60 情景覆盖\n峰值 1122.6 MB", C.navy],
    ];
    gates.forEach((g, i) => {
      const y = 137 + i * 120;
      shape(slide, 60, y, 68, 68, g[3], g[3], "ellipse");
      textBox(slide, g[0], 78, y + 19, 34, 24, 17, C.white, true);
      textBox(slide, g[1], 165, y + 4, 255, 28, 21, C.navy, true);
      textBox(slide, g[2], 440, y + 3, 400, 58, 17, C.dark, false);
      shape(slide, 900, y + 14, 270, 42, i < 3 ? C.paleTeal : C.paleBlue, i < 3 ? C.teal : C.blue);
      textBox(slide, i < 3 ? "PASS → 允许下一步" : "COMPLETE", 922, y + 24, 225, 20, 14, i < 3 ? C.teal : C.blue, true);
      if (i < gates.length - 1) shape(slide, 92, y + 72, 3, 44, C.line, C.line);
    });
    shape(slide, 60, 623, 1110, 38, C.paleRed, C.paleRed);
    textBox(slide, "v1 物理异常 → 禁止用作效果证据；未通过门槛的长训练不会被“结果好看”追认。", 82, 632, 1065, 19, 15, C.red, true);
    addFooter(slide, "209HLA 首次汇总遇到 bool 序列化错误；复用已完成回放修复，未重复消耗 DSSAT 算力");
    addNotes(slide, [
      "docs/208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width_record.md",
      "docs/209HLA_hla_lowIC_v2_weather_physical_gate_record.md",
      "docs/210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo_record.md",
    ], "解释为什么先做 2K：不是把 2K 当结论，而是作为 100K 的质量与内存门槛。");
  }

  // 9. Checkpoint trajectory
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "100K 轨迹：75K 坍缩，100K 恢复；最佳指标分散在不同 checkpoint", "Checkpoint trajectory", 9);
    const chartLeft = 70;
    const chartTop = 150;
    const chartHeight = 310;
    hline(slide, chartLeft, chartTop + chartHeight, 760, C.line, 2);
    [5500, 6000, 6500, 7000].forEach((tick, i) => {
      const y = chartTop + chartHeight - ((tick - 5000) / 2000) * chartHeight;
      hline(slide, chartLeft, y, 760, "E2E8EC", 1);
      textBox(slide, String(tick), 25, y - 9, 42, 18, 11, C.gray, false);
    });
    checkpointRows.forEach((r, i) => {
      const x = chartLeft + 55 + i * 140;
      const h = Math.max(8, ((r.yield - 5000) / 2000) * chartHeight);
      const fill = r.step === "75K" ? C.red : (r.step === "100K" ? C.teal : C.blue);
      shape(slide, x, chartTop + chartHeight - h, 70, h, fill, fill);
      textBox(slide, r.yield.toFixed(0), x - 5, chartTop + chartHeight - h - 26, 80, 20, 13, fill, true);
      textBox(slide, r.step, x + 5, chartTop + chartHeight + 11, 60, 20, 13, C.dark, true);
      addPill(slide, "sig " + r.signatures, x - 2, chartTop + chartHeight + 42, 76, r.signatures <= 1 ? C.paleRed : C.light, r.signatures <= 1 ? C.red : C.blue);
    });
    shape(slide, 880, 150, 340, 357, C.light, C.line);
    textBox(slide, "三个“最优”", 910, 176, 270, 26, 19, C.navy, true);
    textBox(slide, "产量", 910, 230, 85, 22, 14, C.gray, true);
    textBox(slide, "100K · 6840.5", 1000, 226, 185, 28, 20, C.teal, true);
    textBox(slide, "WP_ET", 910, 285, 85, 22, 14, C.gray, true);
    textBox(slide, "10K · 1.502", 1000, 281, 185, 28, 20, C.blue, true);
    textBox(slide, "PFP_N", 910, 340, 85, 22, 14, C.gray, true);
    textBox(slide, "75K · 46.55", 1000, 336, 185, 28, 20, C.orange, true);
    hline(slide, 910, 392, 270, C.line, 1);
    textBox(slide, "但 75K：yield=5586.3\n且动作序列仅 1 种\n→ 不能按单指标选模型", 910, 416, 270, 74, 16, C.dark, true);
    shape(slide, 70, 574, 1150, 72, C.paleTeal, C.paleTeal);
    textBox(slide, "100K 的意义", 92, 594, 120, 20, 13, C.teal, true);
    textBox(slide, "证明延长训练有恢复迹象；但恢复到 I240/N240，所以是“恢复”而非“资源效率前沿突破”。", 220, 589, 972, 36, 18, C.navy, true);
    addFooter(slide, "WP_ET 由 211HLA 对 Summary.OUT / ETCP 精确回放");
    addNotes(slide, [
      "benchmark_results/212HLA_hla_fixed_width_100k_diagnostics/tables/212HLA_checkpoint_old_v1_v2_comparison.csv",
      "benchmark_results/211HLA_hla_v2_exact_wp_et_replays",
    ], "柱高为验证 10 年平均产量；sig 是不同动作序列数量。");
  }

  // 10. Process metrics
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "过程指标告诉我们：验证策略饱和，不像 PPO 全局更新发散", "Training diagnostics", 10);
    const values = [
      ["阶段", "median EV", "EV<0", "mean KL", "train no-op", "RSS MB"],
      ...phaseRows,
    ];
    addTable(slide, values, 52, 132, 830, 380, 15, C.navy);
    shape(slide, 920, 132, 300, 380, C.light, C.line);
    textBox(slide, "关键读法", 948, 158, 240, 28, 20, C.navy, true);
    textBox(slide, "• KL 全程很小\n• 训练 no-op 约 0.916–0.919\n• 训练动作分布未在 75K 突变\n• critic 有短暂负 EV / value-loss 尖峰\n• 但确定性验证在 25K、75K 只剩 1 种序列", 948, 211, 237, 232, 17, C.dark, false);
    shape(slide, 948, 451, 238, 42, C.paleOrange, C.orange);
    textBox(slide, "风险信号 ≠ 单一因果证明", 963, 462, 210, 20, 14, C.orange, true);
    shape(slide, 52, 548, 1168, 96, C.paleBlue, C.paleBlue);
    textBox(slide, "框架修改方向", 74, 570, 130, 22, 13, C.blue, true);
    textBox(slide, "每 5K 做 10 年确定性验证；用动作序列数 + yield/WP_ET/PFP_N/I/N 双门槛回拉 checkpoint，而不是只看训练 reward 或最终 step。", 215, 565, 980, 48, 18, C.navy, true);
    addFooter(slide, "74.2K 附近曾出现 EV≈−6.84，但随后恢复；只作为风险信号记录");
    addNotes(slide, [
      "benchmark_results/212HLA_hla_fixed_width_100k_diagnostics/tables/212HLA_v2_training_phase_process_metrics.csv",
      "docs/212HLA_hla_fixed_width_100k_diagnostics_record.md",
    ], "不要把负 explained variance 直接说成坍缩原因；证据只支持风险相关，不支持单一因果。");
  }

  // 11. Common checkpoint comparison
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "与旧未增强 HLA 同步比较：没有 checkpoint 三指标同时改善", "Old vs augmented", 11);
    const values = [
      ["step", "Δyield", "ΔWP_ET", "ΔPFP_N", "动作序列 新/旧"],
      ["25K", "−10.8", "−0.069", "−0.04", "1 / 10"],
      ["50K", "−121.1", "+0.035", "+5.72", "2 / 2"],
      ["75K", "−745.6", "−0.071", "+20.17", "1 / 4"],
      ["100K", "+596.0", "+0.042", "−22.21", "6 / 2"],
    ];
    const table = addTable(slide, values, 66, 145, 760, 342, 17, C.navy);
    [[1,1],[1,2],[1,3],[2,1],[3,1],[3,2],[4,3]].forEach(([r,c]) => { table.getCell(r,c).fill = C.paleRed; });
    [[2,2],[2,3],[3,3],[4,1],[4,2]].forEach(([r,c]) => { table.getCell(r,c).fill = C.paleTeal; });
    shape(slide, 866, 145, 350, 342, C.light, C.line);
    textBox(slide, "最诚实的解释", 894, 174, 290, 26, 20, C.navy, true);
    textBox(slide, "25K：增强后更固定\n\n50K：效率换产量\n\n75K：低投入坍缩\n\n100K：产量/水效恢复，但氮效率明显下降", 894, 229, 282, 206, 18, C.dark, false);
    shape(slide, 66, 542, 1150, 100, C.paleOrange, C.paleOrange);
    textBox(slide, "证据边界", 88, 565, 105, 22, 13, C.orange, true);
    textBox(slide, "增强后的 100K 优于旧 100K，但旧 25K 仍是略优前沿；不能用“新 100K vs 旧 100K”替代全 checkpoint 公平选择。", 205, 558, 980, 52, 18, C.dark, true);
    addFooter(slide, "差值均为增强 v2 − 旧未增强；共同 checkpoint：25K/50K/75K/100K");
    addNotes(slide, [
      "benchmark_results/212HLA_hla_fixed_width_100k_diagnostics/tables/212HLA_checkpoint_old_v1_v2_comparison.csv",
      "benchmark_results/054_00_hla_lowIC_expanded_action_maskableppo",
    ], "这页防止产生“100K 数字高于旧 100K，所以增强全面成功”的错误结论。");
  }

  // 12. Candidate selection
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "当前应保留三个角色，而不是强行选一个“万能最佳”", "Checkpoint decision", 12);
    addCard(slide, 50, 133, 365, 410, C.blue, "行为优先候选", "新 10K", "yield 6822.3\nWP_ET 1.502\nI228 / N240\n动作序列 10/10\n\n用于后续 HLA reward 消融锚点。");
    addCard(slide, 458, 133, 365, 410, C.teal, "恢复证据", "新 100K", "yield 6840.5\nWP_ET 1.489\nI240 / N240\n动作序列 6/10\n\n证明长训练可从 75K 恢复。");
    addCard(slide, 866, 133, 365, 410, C.orange, "旧前沿基线", "旧 25K", "yield 6844.4\nWP_ET 1.514\nI225 / N240\n动作序列 10/10\n\n新模型尚未越过的比较门槛。");
    shape(slide, 50, 576, 1181, 75, C.navy, C.navy);
    textBox(slide, "选择规则", 74, 596, 100, 22, 13, "B8CAD6", true);
    textBox(slide, "论文/汇报不把固定跨年模板当作成功；yield、WP_ET、PFP_N、I/N 与动作行为必须同时报告。", 185, 591, 1018, 38, 19, C.white, true);
    addFooter(slide, "行为优先 ≠ 最终论文模型；它是下一轮站点专属修改的控制锚点");
    addNotes(slide, [
      "docs/212HLA_hla_fixed_width_100k_diagnostics_record.md",
      "docs/2026-08-24_HLA_10y6_weather_augmentation_100K_exploration_summary.md",
    ], "三个角色对应三类证据：可用行为、长训练恢复、旧前沿约束。");
  }

  // 13. Next actions and closing
  {
    const slide = pres.slides.add();
    slide.background.fill = C.white;
    addHeader(slide, "下一步：冻结有效天气数据，用 HLA 自己的指标修改 reward 与训练门槛", "Site-specific next step", 13);
    const steps = [
      ["1", "冻结 v2", "固定 60 情景、16 动作、观测与验证集"],
      ["2", "单因素 2K", "灌溉成本 / 氮成本 / I+N 成本分别 smoke"],
      ["3", "只跑 10K", "相对新 10K 与旧 25K 做双基线判断"],
      ["4", "达标再扩展", "yield≤1%损失；I/N 至少一项下降；效率不双降；sig≥3"],
    ];
    steps.forEach((s, i) => {
      const y = 132 + i * 94;
      shape(slide, 58, y, 50, 50, i === 0 ? C.teal : C.blue, i === 0 ? C.teal : C.blue, "ellipse");
      textBox(slide, s[0], 75, y + 13, 18, 20, 15, C.white, true);
      textBox(slide, s[1], 135, y + 2, 180, 28, 20, C.navy, true);
      textBox(slide, s[2], 330, y + 2, 850, 48, 17, C.dark, false);
      if (i < steps.length - 1) shape(slide, 81, y + 53, 3, 38, C.line, C.line);
    });
    shape(slide, 58, 532, 1162, 105, C.navy, C.navy);
    textBox(slide, "本次汇报可落地的结论", 86, 554, 260, 22, 13, "A9C8DC", true);
    textBox(slide, "HLA 已完成有效的 10×6 天气增强 100K；策略能恢复但前沿未突破。下一轮不再复制 SY 参数，而按 HLA 的动作多样性和资源效率门槛做站点专属回拉。", 86, 582, 1090, 40, 19, C.white, true);
    addFooter(slide, "完整实验记录、代码定位、复现命令与失败修复均已归档");
    addNotes(slide, [
      "docs/2026-08-24_HLA_10y6_weather_augmentation_100K_exploration_summary.md",
      "configs/210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo.json",
    ], "结束时请求导师确认：下一轮是否按单因素资源成本消融推进，而不是同时改多个超参数。");
  }

  for (const [i, slide] of pres.slides.items.entries()) {
    const png = await pres.export({ slide, format: "png", scale: 1 });
    await writeBlob(path.join(INTERNAL_RENDER_DIR, "slide-" + String(i + 1).padStart(2, "0") + ".png"), png);
  }
  const montage = await pres.export({ format: "webp", montage: true, scale: 1 });
  await writeBlob(MONTAGE, montage);

  const pptx = await PresentationFile.exportPptx(pres);
  await pptx.save(FINAL_PPTX);

  const result = {
    task: "213HLA_hla_weather_aug_100k_advisor_ppt",
    status: "completed",
    pptx: path.relative(ROOT, FINAL_PPTX),
    internal_render_dir: path.relative(ROOT, INTERNAL_RENDER_DIR),
    artifact_montage: path.relative(ROOT, MONTAGE),
    slides: pres.slides.items.length,
    source_record: "docs/2026-08-24_HLA_10y6_weather_augmentation_100K_exploration_summary.md",
  };
  await fs.writeFile(path.join(PPT_DIR, "213HLA_ppt_result.json"), JSON.stringify(result, null, 2), "utf8");
  console.log(JSON.stringify(result, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
