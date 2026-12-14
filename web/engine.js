// In-browser port of the analysis pipeline (app/graph.py + app/rag.py, offline path).
// The same embedding model runs in the browser via transformers.js; role-profile vectors
// are pre-computed by scripts/export_web.py, so results match the Python service.

const MAX_PROFILE_CHARS = 12000;
const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

let kb = null;
let skills = [];
let roleVectors = null;
let embedderPromise = null;

export async function loadKnowledgeBase(url = "./data/kb.json") {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not load the knowledge base (${res.status})`);
  kb = await res.json();
  skills = kb.skills.map((s) => ({ ...s, regexes: s.patterns.map(([src, flags]) => new RegExp(src, flags)) }));
  const bytes = Uint8Array.from(atob(kb.vectors), (c) => c.charCodeAt(0));
  roleVectors = new Float32Array(bytes.buffer);
  return kb;
}

/** Loads the embedding model once (about 25 MB, cached by the browser afterwards). */
export function loadEmbedder() {
  if (!embedderPromise) {
    embedderPromise = import(TRANSFORMERS_URL)
      .then(({ pipeline }) => pipeline("feature-extraction", kb.model.replace("sentence-transformers/", "Xenova/")))
      .catch((err) => {
        embedderPromise = null;
        throw err;
      });
  }
  return embedderPromise;
}

async function embed(text) {
  const extractor = await loadEmbedder();
  const output = await extractor(text, { pooling: "mean", normalize: true });
  return output.data;
}

/* ---------------- skills ---------------- */

export function extractSkills(text) {
  return skills.filter((s) => s.regexes.some((re) => re.test(text))).map((s) => s.name);
}


/* ---------------- role matching (hybrid retrieval) ---------------- */

async function matchRole(target) {
  const semantic = {};
  let usedEmbeddings = true;
  try {
    const q = await embed(`Job role: ${target}`);
    const dim = kb.dim;
    kb.chunks.forEach((chunk, i) => {
      let dot = 0;
      for (let d = 0; d < dim; d++) dot += q[d] * roleVectors[i * dim + d];
      semantic[chunk.role] = Math.max(semantic[chunk.role] ?? -1, dot);
    });
  } catch (err) {
    // Model could not load (offline / blocked CDN): fall back to keyword matching only.
    console.warn("Embedding model unavailable, using keyword matching only:", err);
    usedEmbeddings = false;
    for (const role of kb.roles) semantic[role.id] = 0;
  }

  const querySkills = extractSkills(target);
  const { keywordWeight } = kb.config;
  const scores = {};
  for (const role of kb.roles) {
    let overlap = 0;
    if (querySkills.length) {
      for (const s of querySkills) {
        if (role.core.includes(s)) overlap += 2;
        else if (role.nice.includes(s)) overlap += 1;
      }
      overlap /= 2 * querySkills.length;
    }
    scores[role.id] = (1 - keywordWeight) * semantic[role.id] + keywordWeight * overlap;
  }
  const t = target.trim().toLowerCase();
  for (const role of kb.roles) {
    if (t === role.title.toLowerCase() || role.aliases.some((a) => a.toLowerCase() === t)) scores[role.id] = 1;
  }
  const ranked = Object.entries(scores)
    .sort((a, b) => b[1] - a[1])
    .map(([id, score]) => {
      const role = kb.roles.find((r) => r.id === id);
      return { id, title: role.title, confidence: Math.round(Math.min(Math.max(score, 0), 1) * 1000) / 1000 };
    });
  return { ranked, usedEmbeddings };
}

/* ---------------- profile ---------------- */

function heuristicProfile(text, found) {
  const lower = text.toLowerCase();
  let years = 0;
  for (const m of text.matchAll(/(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b/gi)) years = Math.max(years, parseFloat(m[1]));
  years = Math.min(years, 40);
  let level;
  if (years >= 6) level = "senior";
  else if (years >= 3) level = "mid";
  else if (years >= 1) level = "junior";
  else if (/\b(pursuing|currently studying|final[- ]year|expected graduation|undergraduate student)\b/.test(lower)) level = "student";
  else level = "fresher";
  return {
    name: null,
    headline: `${level[0].toUpperCase()}${level.slice(1)} candidate with ${found.length} recognised technical skills`,
    experience_level: level,
    years_experience: years,
    skills: found,
    highlights: [],
  };
}

/* ---------------- plan ---------------- */

const article = (word) => ("aeiou".includes(word[0].toLowerCase()) ? "an" : "a");

function templatePlan(role, s, resources, ready) {
  const strengths = s.matched.slice(0, 4).join(", ") || "your general programming background";
  const bySkill = Object.fromEntries(resources.map((r) => [r.skill, r]));
  const weeks = [];
  if (ready) {
    weeks.push({ week: 1, focus: "Interview fundamentals", skills: [], tasks: role.interviewFocus.slice(0, 4).map((t) => `Prepare for: ${t}`) });
  }
  const gapSkills = [...s.missingCore, ...s.missingNice].slice(0, kb.config.maxGaps);
  for (let i = 0; i < gapSkills.length; i += 2) {
    const pair = gapSkills.slice(i, i + 2);
    const tasks = [];
    for (const skill of pair) {
      const res = bySkill[skill];
      if (res?.links.length) tasks.push(`Work through "${res.links[0].title}" for ${skill}`);
      if (res?.practice) tasks.push(res.practice);
      if (!res) {
        tasks.push(`Learn the fundamentals of ${skill} from its official documentation or a well-reviewed beginner course`);
        tasks.push(`Apply ${skill} in a small hands-on exercise and note what you learned`);
      }
    }
    weeks.push({ week: weeks.length + 1, focus: pair.join(" & "), skills: pair, tasks });
  }
  const gapSet = new Set([...s.missingCore, ...s.missingNice]);
  const projects = [...role.projects]
    .sort((a, b) => b.skills.filter((x) => gapSet.has(x)).length - a.skills.filter((x) => gapSet.has(x)).length)
    .slice(0, 2);
  if (projects.length) {
    weeks.push({
      week: weeks.length + 1, focus: "Portfolio project", skills: projects[0].skills,
      tasks: [`Build "${projects[0].title}": ${projects[0].description}`,
        "Write a README with architecture, setup steps and screenshots",
        "Deploy it and add the live link to your resume"],
    });
  }
  const summary = ready
    ? `You already cover every core skill for ${article(role.title)} ${role.title} role (${s.score}% overall match). Your strongest areas are ${strengths}. Focus on interview preparation and on showing your skills through polished, deployed projects.`
    : `You match ${s.score}% of what ${article(role.title)} ${role.title} role looks for. Your strongest areas are ${strengths}. The biggest gaps to close first are ${(s.missingCore.slice(0, 3).join(", ") || s.missingNice.slice(0, 3).join(", "))}.`;
  return { summary, weeks, projects, interview_tips: role.interviewFocus };
}

/* ---------------- pipeline ---------------- */

const tick = () => new Promise((r) => setTimeout(r, 0));

/**
 * Runs the same steps as the LangGraph workflow and reports each one through onStep,
 * mirroring the server's streamed events: { node, ms, detail }.
 */
export async function analyze(targetRole, profileText, onStep = () => {}) {
  const trace = [];
  const step = async (node, fn) => {
    const start = performance.now();
    const { detail, ...out } = await fn();
    const evt = { node, ms: Math.round(performance.now() - start), detail };
    trace.push(evt);
    onStep(evt);
    await tick();
    return out;
  };
  const target = targetRole.trim();
  const text = profileText.slice(0, MAX_PROFILE_CHARS);

  // match_role and analyze_profile are independent (parallel branches in the server graph).
  const { profile } = await step("analyze_profile", async () => {
    const found = extractSkills(text);
    return { profile: heuristicProfile(text, found), detail: `Keyword extraction found ${found.length} skills` };
  });

  const { ranked, roleSource, notice } = await step("match_role", async () => {
    const { ranked, usedEmbeddings } = await matchRole(target);
    const best = ranked[0];
    const how = usedEmbeddings ? "match" : "keyword match";
    if (best.confidence >= kb.config.matchThreshold) {
      return { ranked, roleSource: "knowledge_base", notice: null, detail: `'${target}' -> ${best.title} (${how} ${best.confidence.toFixed(2)})` };
    }
    return {
      ranked, roleSource: "closest_match",
      notice: `There's no built-in profile for “${target}” yet, so you're compared with the closest role we have: ${best.title}. The full version with Gemini generates a custom profile for any role.`,
      detail: `no close match for '${target}'; using closest role ${best.title} (${best.confidence.toFixed(2)})`,
    };
  });
  const role = kb.roles.find((r) => r.id === ranked[0].id);

  const gaps = await step("detect_gaps", async () => {
    const have = new Set(profile.skills);
    const roleSkills = [...role.core, ...role.nice];
    const matched = roleSkills.filter((x) => have.has(x));
    const missingCore = role.core.filter((x) => !have.has(x));
    const missingNice = role.nice.filter((x) => !have.has(x));
    const extra = profile.skills.filter((x) => !roleSkills.includes(x));
    const { coreWeight, niceWeight } = kb.config;
    const total = coreWeight * role.core.length + niceWeight * role.nice.length;
    const got = coreWeight * (role.core.length - missingCore.length) + niceWeight * (role.nice.length - missingNice.length);
    const score = total ? Math.round((100 * got) / total) : 0;
    return { matched, missingCore, missingNice, extra, score, detail: `score ${score}/100, ${missingCore.length} core and ${missingNice.length} nice-to-have gaps` };
  });

  const { resources } = await step("retrieve_resources", async () => {
    const list = [...gaps.missingCore, ...gaps.missingNice].slice(0, kb.config.maxGaps)
      .map((sk) => kb.resources[sk]).filter(Boolean);
    return { resources: list, detail: `retrieved learning resources for ${list.length} skills` };
  });

  const ready = gaps.missingCore.length === 0;
  const { plan } = await step(ready ? "interview_prep" : "build_learning_plan", async () => {
    const p = templatePlan(role, gaps, resources, ready);
    return { plan: p, detail: `built a ${p.weeks.length}-week plan from retrieved resources` };
  });

  return {
    mode: "offline",
    target_role: target,
    role_source: roleSource,
    notice,
    matched_role: ranked[0],
    alternative_roles: ranked.slice(1, 3),
    profile,
    match_score: gaps.score,
    matched_skills: gaps.matched,
    missing_core: gaps.missingCore,
    missing_nice: gaps.missingNice,
    extra_skills: gaps.extra,
    plan,
    resources,
    trace,
  };
}

export const knowledgeBase = () => kb;
