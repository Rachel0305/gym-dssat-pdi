import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

import { Presentation, PresentationFile, FileBlob } from "@oai/artifact-tool";

const workspaceDir = path.resolve(process.env.SLIDE3_WORKSPACE ?? ".");
const skillDir = path.resolve(process.env.SLIDE3_SKILL_DIR ?? ".");
const buildDir = path.resolve(process.env.SLIDE3_BUILD_DIR ?? path.join(workspaceDir, ".codex-slide3-pptx-build"));
const stagingDir = path.join(workspaceDir, ".codex-slide3-pptx-finalizer");
const finalPptx = path.join(workspaceDir, "docs", "presentation_yc_ppo_slide3_fixed_klguard_assets.pptx");
const keyNumbersPath = path.join(workspaceDir, "results", "presentation_yc_ppo_slide3_key_numbers.csv");
const endpointPath = path.join(workspaceDir, "results", "presentation_yc_ppo_slide3_rng2_endpoint_table.csv");

const { resolvePresentationFont, finalizePresentation } = await import(
  pathToFileURL(path.join(skillDir, "container_tools/artifact_tool_utils.mjs")).href,
);

function parseCsvLine(line) {
  const cells = [];
  let current = "";
  let quoted = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (quoted && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        quoted = !quoted;
      }
    } else if (ch === "," && !quoted) {
      cells.push(current);
      current = "";
    } else {
      current += ch;
    }
  }
  cells.push(current);
  return cells;
}

function readSimpleCsv(text) {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  const headers = parseCsvLine(lines[0]);
  return lines.slice(1).map((line) => {
    const values = parseCsvLine(line);
    return Object.fromEntries(headers.map((header, index) => [header, values[index] ?? ""]));
  });
}

function addText(slide, text, position, style, fill = "none", line = { fill: "none", width: 0 }) {
  const shape = slide.shapes.add({ geometry: "textbox", position, fill, line });
  shape.text = text;
  shape.text.style = {
    typeface: style.typeface,
    fontSize: style.fontSize,
    bold: style.bold ?? false,
    color: style.color ?? "#1B2733",
    autoFit: "shrinkTextOnOverflow",
  };
  return shape;
}

const keyRows = readSimpleCsv(await fs.readFile(keyNumbersPath, "utf8"));
const endpointRows = readSimpleCsv(await fs.readFile(endpointPath, "utf8"));
const key = Object.fromEntries(keyRows.map((row) => [row.metric, row.value]));
const controlEndpoint = endpointRows.find((row) => row.branch === "CONTROL");
const guardEndpoint = endpointRows.find((row) => row.branch === "KL-GUARD");
if (!key.control_100k_yield || !key.klguard_100k_yield || !controlEndpoint || !guardEndpoint) {
  throw new Error("Required generated Slide 3 values are missing from the input CSVs");
}

await fs.mkdir(buildDir, { recursive: true });
await fs.mkdir(stagingDir, { recursive: true });
await fs.mkdir(path.dirname(finalPptx), { recursive: true });

const family = resolvePresentationFont();
const presentation = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const slide = presentation.slides.add();
slide.background.fill = "#FFFFFF";

addText(
  slide,
  "Slide 3 task record: fixed KL-GUARD rescue",
  { left: 64, top: 42, width: 1150, height: 48 },
  { typeface: family, fontSize: 30, bold: true, color: "#1B2733" },
);
addText(
  slide,
  "YC PPO Original seed1 / RNG2 · existing-result backup, not the final group-meeting deck",
  { left: 66, top: 92, width: 1150, height: 28 },
  { typeface: family, fontSize: 15, color: "#5C6873" },
);

slide.shapes.add({
  geometry: "rect",
  position: { left: 64, top: 140, width: 1152, height: 70 },
  fill: "#F2EAF3",
  line: { fill: "none", width: 0 },
});
addText(
  slide,
  "Primary conclusion",
  { left: 88, top: 154, width: 190, height: 22 },
  { typeface: family, fontSize: 14, bold: true, color: "#6F3E73" },
);
addText(
  slide,
  "Fixed KL guard partially rescued a known collapsing trajectory.",
  { left: 88, top: 178, width: 1040, height: 28 },
  { typeface: family, fontSize: 19, bold: true, color: "#1B2733" },
);

addText(
  slide,
  "Recorded endpoint evidence",
  { left: 72, top: 248, width: 470, height: 28 },
  { typeface: family, fontSize: 20, bold: true, color: "#1B2733" },
);
addText(
  slide,
  `CONTROL 100K yield: ${Number(controlEndpoint.mean_yield_100k).toFixed(3)} kg/ha\n` +
    `KL-GUARD 100K yield: ${Number(guardEndpoint.mean_yield_100k).toFixed(3)} kg/ha\n` +
    `Yield difference: +${Number(key.delta_yield_100k).toFixed(3)} kg/ha\n` +
    `Effective threshold: ${Number(key.effective_kl_threshold).toExponential(1)} · guard not frozen: ${key.guard_not_frozen}`,
  { left: 74, top: 285, width: 500, height: 130 },
  { typeface: family, fontSize: 18, color: "#334653" },
);

addText(
  slide,
  "Evidence and outputs",
  { left: 650, top: 248, width: 520, height: 28 },
  { typeface: family, fontSize: 20, bold: true, color: "#1B2733" },
);
addText(
  slide,
  "Inputs\n" +
    "• rescue decision CSV and checkpoint validation CSVs\n" +
    "• CONTROL vs KL-GUARD comparison and late-update summary\n\n" +
    "Outputs\n" +
    "• trajectory CSV + PNG\n" +
    "• late-update CSV + PNG\n" +
    "• endpoint table CSV + key numbers CSV",
  { left: 652, top: 285, width: 540, height: 168 },
  { typeface: family, fontSize: 15, color: "#334653" },
);

slide.shapes.add({
  geometry: "rect",
  position: { left: 64, top: 500, width: 1152, height: 112 },
  fill: "#F4F7F8",
  line: { fill: "none", width: 0 },
});
addText(
  slide,
  "Scope boundary",
  { left: 88, top: 516, width: 180, height: 22 },
  { typeface: family, fontSize: 14, bold: true, color: "#506A80" },
);
addText(
  slide,
  "No new training, validation rerun, DSSAT rerun, tuning, or PPO/DSSAT logic change. " +
    "The late-KL panel remains descriptive only. GitHub push was not performed because this task did not include separate remote-write confirmation.",
  { left: 88, top: 543, width: 1080, height: 52 },
  { typeface: family, fontSize: 15, color: "#334653" },
);

slide.speakerNotes.textFrame.setText(
  "Task-record backup for prompt 028_04. Sources: docs/yc_ppo_original_seed1_rng2_kl_guard_rescue.md; " +
    "results/yc_ppo_s1_rng2_klguard_training_metrics.csv; results/yc_ppo_s1_rng2_klguard_checkpoint_validation.csv; " +
    "results/yc_ppo_s1_rng2_control_vs_klguard.csv; results/yc_ppo_s1_rng2_control_vs_klguard_late_update_summary.csv; " +
    "results/yc_ppo_s1_rng2_klguard_rescue_decision.csv. This is not the polished group-meeting deck."
);

const candidatePath = path.join(buildDir, "candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);
const draftPreview = await presentation.export({ slide, format: "png", scale: 1 });
await fs.writeFile(path.join(buildDir, "draft-slide-1.png"), new Uint8Array(await draftPreview.arrayBuffer()));

const requirements = {
  explicitTotalSlideCount: 1,
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [],
  fontPolicy: { basis: "design", families: [family] },
  verifyArtifactToolImport: true,
};
const expectedSlideSizeEmu = "12192000,6858000";
const receiptPath = path.join(stagingDir, "presentation_yc_ppo_slide3_fixed_klguard_assets.pptx.validation.json");
await finalizePresentation({
  ...requirements,
  workspaceDir,
  candidatePath,
  finalPath: finalPptx,
  pythonExecutable: process.env.SLIDE3_RUNTIME_PYTHON,
  integrityValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", expectedSlideSizeEmu, "--validate-heading-fit"],
  fontPolicy: { basis: "design", families: [family] },
  receiptPath,
});

const finalPresentation = await PresentationFile.importPptx(await FileBlob.load(finalPptx));
const finalSlide = finalPresentation.slides.getItemAt(0);
const finalPreview = await finalPresentation.export({ slide: finalSlide, format: "png", scale: 1 });
await fs.writeFile(path.join(buildDir, "final-slide-1.png"), new Uint8Array(await finalPreview.arrayBuffer()));
const inspection = await finalPresentation.inspect({ kind: "slide,textbox,shape,notes,layout", maxChars: 10000 });
console.log(JSON.stringify({ finalPptx, candidatePath, receiptPath, inspection: inspection.ndjson }));
