import {readFileSync,writeFileSync} from "node:fs";
import {stripTypeScriptTypes} from "node:module";

// The approved campus and shoreline live in public/scene.js.
// Recompile only the TypeScript rig so rebuilding never rolls back the scene.
const source=readFileSync(new URL("./rig.ts",import.meta.url),"utf8");
writeFileSync(new URL("./public/rig.js",import.meta.url),stripTypeScriptTypes(source).replace(/[ \t]+$/gm, ""));
