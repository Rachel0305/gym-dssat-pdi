import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

import { Presentation, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = path.resolve(process.env.SLIDE4_WORKSPACE ?? ".");
const skillDir = path.resolve(process.env.SLIDE4_SKILL_DIR ?? ".");
const buildDir = path.resolve(process.env.SLIDE4_BUILD_DIR ?? path.join(workspaceDir, ".codex-slide4-pptx-build"));
const stagingDir = path.join(workspaceDir, ".codex-slide4-pptx-finalizer");
const finalPptx = path.join(workspaceDir, "docs", "presentation_yc_ppo_slide4_multirng_assets_backup_only.pptx");
const keyNumbersPath = path.join(workspaceDir, "results", "presentation_yc_ppo_slide4_key_numbers.csv");
const summaryPath = path.join(workspaceDir, "results", "presentation_yc_ppo_slide4_multirng_summary.csv");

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

function readCsv(text) {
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

const keyRows = readCsv(await fs.readFile(keyNumbersPath, "utf8"));
const summaryRows = readCsv(await fs.readFile(summaryPath, "utf8"));
const key = Object.fromEntries(keyRows.map((row) => [row.metric, row.value]));
const summary = summaryRows[0];
if (!key.decision || !summary || !key.rng2_delta_yield) {
  throw new Error("Generated Slide 4 key-number inputs are missing");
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
  "Slide 4 task record: fixed KL-GUARD across five RNG continuations",
  { left: 64, top: 36, width: 1145, height: 44 },
  { typeface: family, fontSize: 28, bold: true, color: "#1B2733" },
);
addText(
  slide,
  "PPO Original seed1 · same 75K checkpoint · held-out validation 2014–2023",
  { left: 66, top: 82, width: 800, height: 26 },
  { typeface: family, fontSize: 15, color: "#5C6873" },
);

slide.shapes.add({
  geometry: "rect",
  position: { left: 64, top: 124, width: 1152, height: 54 },
  fill: "#F6F0E8",
  line: { fill: "none", width: 0 },
});
addText(
  slide,
  "BACKUP ONLY",
  { left: 86, top: 139, width: 180, height: 22 },
  { typeface: family, fontSize: 16, bold: true, color: "#A06B32" },
);
addText(
  slide,
  "NOT the final group-meeting deck",
  { left: 280, top: 139, width: 470, height: 22 },
  { typeface: family, fontSize: 16, bold: true, color: "#5C6873" },
);
addText(
  slide,
  "Archive record for prompt 028_05",
  { left: 820, top: 140, width: 360, height: 20 },
  { typeface: family, fontSize: 13, color: "#5C6873" },
);

addText(
  slide,
  "KL_GUARD_MULTIRNG_PROMISING",
  { left: 72, top: 212, width: 760, height: 36 },
  { typeface: family, fontSize: 24, bold: true, color: "#865486" },
);
addText(
  slide,
  "Fixed KL-GUARD reduced full-collapse count from 1/5 to 0/5. RNG2 provides the main partial rescue; the other four continuations changed only minimally.",
  { left: 74, top: 255, width: 1110, height: 46 },
  { typeface: family, fontSize: 17, color: "#334653" },
);

slide.shapes.add({ geometry: "line", position: { left: 638, top: 328, width: 0, height: 220 }, line: { fill: "#D4DCE2", width: 1 } });

addText(slide, "Key numbers", { left: 72, top: 334, width: 300, height: 26 }, { typeface: family, fontSize: 19, bold: true, color: "#1B2733" });
addText(
  slide,
  `CONTROL full collapse: ${key.control_full_collapse}\n` +
    `KL-GUARD full collapse: ${key.klguard_full_collapse}\n` +
    `RNG2 Δyield at 100K: ${key.rng2_delta_yield} kg ha⁻¹\n` +
    `Material harm flagged: ${key.material_harm}`,
  { left: 74, top: 374, width: 490, height: 136 },
  { typeface: family, fontSize: 20, color: "#334653" },
);

addText(slide, "Evidence scope", { left: 688, top: 334, width: 300, height: 26 }, { typeface: family, fontSize: 19, bold: true, color: "#1B2733" });
addText(
  slide,
  "Five paired RNG continuations from one 75K checkpoint\n" +
    "RNG2: full collapse to non-collapse, partial rescue\n" +
    "approx_kl: descriptive only, not causal\n" +
    "This page is seed1 multirng validation, not cross-seed generalization",
  { left: 690, top: 374, width: 500, height: 142 },
  { typeface: family, fontSize: 17, color: "#334653" },
);

slide.shapes.add({
  geometry: "rect",
  position: { left: 64, top: 574, width: 1152, height: 78 },
  fill: "#F4F7F8",
  line: { fill: "none", width: 0 },
});
addText(
  slide,
  "Scope boundary",
  { left: 88, top: 590, width: 180, height: 20 },
  { typeface: family, fontSize: 14, bold: true, color: "#506A80" },
);
addText(
  slide,
  "No new training, validation rerun, DSSAT rerun, tuning, PPO/DSSAT logic change, or final group deck. Source data and slide-ready PNG/SVG/CSV assets are archived separately.",
  { left: 268, top: 588, width: 900, height: 40 },
  { typeface: family, fontSize: 15, color: "#334653" },
);

slide.speakerNotes.textFrame.setText(
  "Backup-only task record for prompt 028_05. Sources: docs/yc_ppo_original_seed1_5rng_klguard_paired_validation.md; " +
    "results/yc_ppo_s1_5rng_control_vs_klguard_paired.csv; results/yc_ppo_s1_5rng_control_vs_klguard_late_update_summary.csv; " +
    "results/yc_ppo_s1_5rng_klguard_summary.csv; results/yc_ppo_s1_5rng_klguard_decision.csv; " +
    "results/presentation_yc_ppo_slide4_multirng_paired_100k.csv; results/presentation_yc_ppo_slide4_multirng_summary.csv. " +
    "This PPTX is BACKUP ONLY and NOT the final group-meeting deck."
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
const receiptPath = path.join(stagingDir, "presentation_yc_ppo_slide4_multirng_assets_backup_only.pptx.validation.json");
await finalizePresentation({
  ...requirements,
  workspaceDir,
  candidatePath,
  finalPath: finalPptx,
  pythonExecutable: process.env.SLIDE4_RUNTIME_PYTHON,
  integrityValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", expectedSlideSizeEmu, "--validate-heading-fit"],
  receiptPath,
});

console.log(JSON.stringify({ finalPptx, candidatePath, receiptPath }));
