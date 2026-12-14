// Keep pi's own discovery, trust checks and /skill: commands. Only abbreviate
// the standard global layout, where a name identifies the file unambiguously.
import { homedir } from "node:os";
import { join } from "node:path";

export default function trellisSkills(pi) {
  pi.on("before_agent_start", ({ systemPromptOptions: options }) => {
    if (!options?.selectedTools?.includes("read") || !options.sections ||
        options.forceSystemPrompt || !Array.isArray(options.skills)) return;
    const root = join(homedir(), ".agents", "skills");
    const names = [];
    const others = [];
    for (const skill of options.skills) {
      if (!skill.disableModelInvocation && /^[a-z0-9][a-z0-9-]{0,63}$/.test(skill.name) &&
          skill.filePath === join(root, skill.name, "SKILL.md")) {
        names.push(skill.name);
      } else {
        others.push(skill);
      }
    }
    if (names.length <= 3) return;
    options.skills = others;
    options.sections.trellis_skills =
      "For a relevant skill, use read on " + root + "/NAME/SKILL.md before starting. " +
      "Replace NAME with one of: " + names.sort().join(", ") + ".";
  });
}
