import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = path.resolve(process.env.SLIDE3_WORKSPACE ?? ".");
const buildDir = path.resolve(process.env.SLIDE3_BUILD_DIR ?? path.join(workspaceDir, ".codex-slide3-pptx-build"));
const finalPptx = path.join(workspaceDir, "docs", "presentation_yc_ppo_slide3_fixed_klguard_assets.pptx");
const presentation = await PresentationFile.importPptx(await FileBlob.load(finalPptx));
const slide = presentation.slides.getItem(0);
const preview = await presentation.export({ slide, format: "png", scale: 1 });
const previewPath = path.join(buildDir, "final-slide-1-verified.png");
await fs.writeFile(previewPath, new Uint8Array(await preview.arrayBuffer()));
const inspection = await presentation.inspect({ kind: "slide,textbox,shape,notes,layout", maxChars: 10000 });
console.log(JSON.stringify({ finalPptx, previewPath, inspection: inspection.ndjson }));
