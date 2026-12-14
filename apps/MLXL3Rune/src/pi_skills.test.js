import { test, expect } from "bun:test";
import { homedir } from "node:os";
import { join } from "node:path";
import extension from "./pi_skills.js";

function prepare(skills, changes = {}) {
  const options = { selectedTools: ["read"], sections: { project: "keep me" }, skills, ...changes };
  extension({ on(event, handler) {
    expect(event).toBe("before_agent_start");
    handler({systemPromptOptions: options});
  }});
  return options;
}
const skill = name => ({ name, filePath: join(homedir(), ".agents", "skills", name, "SKILL.md") });
const globals = ["delta","beta","gamma","alpha"].map(skill);

test("the same names in any order produce a stable index without altering discovery", () => {
  const permutations = items => items.length ? items.flatMap((item,i) =>
    permutations(items.filter((_,j) => j !== i)).map(rest => [item,...rest])) : [[]];
  const orders = permutations(globals);
  expect(orders.length).toBe(24);
  for (const skills of orders) {
    const {sections, skills: remaining} = prepare(skills);
    expect(sections.project).toBe("keep me");
    expect(sections.trellis_skills).toContain("alpha, beta, delta, gamma");
    expect(sections.trellis_skills).toContain("/NAME/SKILL.md");
    expect(remaining).toEqual([]);
    expect(skills).toHaveLength(4);
  }
});

test("leave custom, hidden and project skills to pi and preserve forced prompts", () => {
  const other = [{...skill("hidden"),disableModelInvocation:true},
    {name:"project",filePath:"/project/.agents/skills/project/SKILL.md"},skill("../escape")];
  const result=prepare([...globals,...other]);
  expect(result.skills).toEqual(other);
  expect(result.sections.trellis_skills).not.toContain("hidden");
  for (const changes of [{selectedTools:[]},{forceSystemPrompt:"fixed"}]) {
    expect(prepare(globals,changes).skills).toEqual(globals);
  }
  expect(prepare(globals.slice(0,3)).sections.trellis_skills).toBeUndefined();
});
