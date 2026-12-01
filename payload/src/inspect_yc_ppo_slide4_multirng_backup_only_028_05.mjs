import fs from "node:fs/promises";
import path from "node:path";

import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = path.resolve(process.env.SLIDE4_WORKSPACE ?? ".");
const buildDir = path.resolve(process.env.SLIDE4_BUILD_DIR ?? path.join(workspaceDir, ".codex-slide4-pptx-build"));
const finalPptx = path.join(workspaceDir, "docs", "presentation_yc_ppo_slide4_multirng_assets_backup_only.pptx");
const presentation = await PresentationFile.importPptx(await FileBlob.load(finalPptx));
const slide = presentation.slides.getItem(0);
const preview = await presentation.export({ slide, format: "png", scale: 1 });
const previewPath = path.join(buildDir, "final-slide-1-verified.png");
await fs.writeFile(previewPath, new Uint8Array(await preview.arrayBuffer()));
const inspection = await presentation.inspect({ kind: "slide,textbox,shape,notes,layout", maxChars: 12000 });
console.log(JSON.stringify({ finalPptx, previewPath, inspection: inspection.ndjson }));
