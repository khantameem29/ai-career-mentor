"use strict";

const $ = (sel) => document.querySelector(sel);

const SAMPLE_PROFILE = `Priya Sharma
Final-year B.Tech Computer Science student, graduating 2026.

Experience
Software Developer Intern, a fintech startup (6 months)
- Built REST APIs in Python with Flask and PostgreSQL for a loan-tracking dashboard.
- Wrote SQL reports and automated weekly data exports with Pandas.
- Containerised the service with Docker and set up GitHub Actions for tests.

Projects
- Study Buddy: a chatbot that answers questions from lecture notes using the Gemini API,
  LangChain and a Chroma vector store (RAG).
- Movie recommender with scikit-learn and NumPy, deployed as a Streamlit app.

Skills: Python, SQL, JavaScript, HTML, CSS, React, Git, Machine Learning, Prompt Engineering.`;

/* Small DOM helper: every piece of text goes through textContent, so model output can never inject HTML. */
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v == null) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const chip = (text, kind = "") => el("span", { class: `chip ${kind}`, text });

/* ---------- theme ---------- */

$("#theme-toggle").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("acm-theme", next);
});

/* ---------- startup ---------- */

async function loadMeta() {
  const badge = $("#mode-badge");
  try {
    const [health, roles] = await Promise.all([
      fetch("/api/health").then((r) => r.json()),
      fetch("/api/roles").then((r) => r.json()),
    ]);
    if (health.mode === "gemini") {
      badge.textContent = "Gemini · live";
      badge.className = "badge badge-live";
    } else if (health.llm_error) {
      badge.textContent = "Gemini unavailable · offline";
      badge.className = "badge badge-offline";
      badge.title = "The Gemini API key or model could not be used, so the app is running in offline mode.";
    } else {
      badge.textContent = "Offline demo mode";
      badge.className = "badge badge-offline";
      badge.title = "No Gemini API key configured: profile reading and plans use deterministic fallbacks. RAG retrieval and gap analysis are fully active.";
    }
    const list = $("#role-options");
    const chips = $("#role-chips");
    const seen = new Set();
    for (const role of roles) {
      for (const title of [role.title, ...role.aliases]) {
        if (seen.has(title.toLowerCase())) continue;
        seen.add(title.toLowerCase());
        list.append(el("option", { value: title }));
      }
      const b = el("button", { type: "button", class: "chip", text: role.title });
      b.addEventListener("click", () => { $("#target-role").value = role.title; });
      chips.append(b);
    }
  } catch {
    badge.textContent = "API unreachable";
  }
}

/* ---------- form behaviour ---------- */

let activeTab = "upload";
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => switchTab(tab.dataset.tab));
});

function switchTab(name) {
  activeTab = name;
  document.querySelectorAll(".tab").forEach((t) => {
    const on = t.dataset.tab === name;
    t.classList.toggle("active", on);
    t.setAttribute("aria-selected", String(on));
  });
  document.querySelectorAll(".tab-panel").forEach((p) => { p.hidden = p.dataset.panel !== name; });
}

const fileInput = $("#resume-file");
const dropzone = $("#dropzone");

function showFile(file) {
  dropzone.classList.toggle("has-file", Boolean(file));
  $("#dropzone-text").replaceChildren(
    file
      ? el("span", {}, el("strong", { text: file.name }), el("br"), el("small", { text: `${(file.size / 1024).toFixed(0)} KB · click to change` }))
      : el("span", {}, el("strong", { text: "Drop your resume here" }), " or click to browse")
  );
}

fileInput.addEventListener("change", () => showFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((evt) => dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((evt) => dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); }));
dropzone.addEventListener("drop", (e) => {
  if (e.dataTransfer.files.length) {
    fileInput.files = e.dataTransfer.files;
    showFile(fileInput.files[0]);
  }
});

$("#sample-btn").addEventListener("click", () => {
  switchTab("paste");
  $("#profile-text").value = SAMPLE_PROFILE;
  if (!$("#target-role").value) $("#target-role").value = "AI Engineer";
});

/* ---------- live progress (driven by the server's stream of graph steps) ---------- */

const STEP_KEY = { build_learning_plan: "plan", interview_prep: "plan" };

function resetProgress() {
  const list = $("#progress");
  list.querySelectorAll("li").forEach((li) => {
    li.classList.remove("active", "done");
    li.querySelector(".step-detail")?.remove();
  });
  // match_role and analyze_profile run in parallel, so both start together.
  list.querySelectorAll('[data-step="match_role"], [data-step="analyze_profile"]').forEach((li) => li.classList.add("active"));
  list.hidden = false;
}

function markStep(node, detail, ms) {
  const key = STEP_KEY[node] || node;
  const li = document.querySelector(`#progress [data-step="${key}"]`);
  if (!li) return;
  li.classList.remove("active");
  li.classList.add("done");
  li.append(el("span", { class: "step-detail", text: `${detail} · ${ms} ms` }));
  const steps = [...document.querySelectorAll("#progress li")];
  const next = steps.find((s) => !s.classList.contains("done"));
  if (next && steps.slice(0, 2).every((s) => s.classList.contains("done"))) next.classList.add("active");
}

/* Reads a text/event-stream response body and calls onEvent for each JSON `data:` message. */
async function readEventStream(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const line = raw.split("\n").find((l) => l.startsWith("data: "));
      if (line) onEvent(JSON.parse(line.slice(6)));
    }
  }
}

/* ---------- submit ---------- */

$("#analyze-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const error = $("#form-error");
  error.hidden = true;

  const role = $("#target-role").value.trim();
  const text = $("#profile-text").value.trim();
  const file = fileInput.files[0];
  if (role.length < 2) return showError("Enter the role you are aiming for.");
  if (activeTab === "upload" && !file) return showError("Upload your resume, or switch to “Paste text”.");
  if (activeTab === "paste" && text.length < 30) return showError("Paste a few lines about your skills and experience.");

  const body = new FormData();
  body.append("target_role", role);
  if (activeTab === "upload") body.append("resume", file);
  else body.append("profile_text", text);

  const btn = $("#submit-btn");
  btn.disabled = true;
  btn.classList.add("loading");
  btn.querySelector(".btn-label").textContent = "Analysing…";
  resetProgress();

  try {
    const res = await fetch("/api/analyze/stream", { method: "POST", body });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join(", ") : data.detail;
      throw new Error(detail || `Request failed (${res.status})`);
    }
    let finished = false;
    await readEventStream(res, (evt) => {
      if (evt.type === "step") markStep(evt.node, evt.detail, evt.ms);
      else if (evt.type === "result") { finished = true; renderResults(evt.data); }
      else if (evt.type === "error") throw new Error(evt.message);
    });
    if (!finished) throw new Error("The connection closed before the analysis finished. Please try again.");
  } catch (err) {
    $("#progress").hidden = true;
    showError(err.message || "Something went wrong. Please try again.");
  } finally {
    btn.disabled = false;
    btn.classList.remove("loading");
    btn.querySelector(".btn-label").textContent = "Analyse my profile";
  }

  function showError(msg) {
    error.textContent = msg;
    error.hidden = false;
  }
});

/* ---------- results ---------- */

function scoreRing(score) {
  const r = 62, c = 2 * Math.PI * r;
  const wrap = el("div", { class: "ring", role: "img", "aria-label": `Match score ${score} out of 100` });
  wrap.innerHTML = `
    <svg viewBox="0 0 148 148">
      <defs><linearGradient id="ringGrad" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" class="ring-stop-a"/><stop offset="100%" class="ring-stop-b"/></linearGradient></defs>
      <circle class="ring-track" cx="74" cy="74" r="${r}" fill="none" stroke-width="12"/>
      <circle class="ring-value" cx="74" cy="74" r="${r}" fill="none" stroke-width="12"
        stroke-dasharray="${c}" stroke-dashoffset="${c}"/>
    </svg>`;
  wrap.append(el("div", { class: "ring-label" }, el("div", {}, el("b", { text: String(score) }), el("span", { text: "MATCH" }))));
  requestAnimationFrame(() => requestAnimationFrame(() => {
    wrap.querySelector(".ring-value").style.strokeDashoffset = String(c * (1 - score / 100));
  }));
  return wrap;
}

function skillGroup(title, skills, kind, empty) {
  return el("div", { class: "skill-group" },
    el("h3", {}, title, el("span", { class: "count", text: String(skills.length) })),
    skills.length ? el("div", { class: "chips" }, skills.map((s) => chip(s, kind))) : el("p", { class: "muted small", text: empty }));
}

function renderResults(d) {
  const out = $("#results");
  const p = d.profile;
  const levelLabel = { student: "Student", fresher: "Fresher", junior: "Junior", mid: "Mid-level", senior: "Senior" }[p.experience_level];

  const overview = el("div", { class: "card overview" },
    scoreRing(d.match_score),
    el("div", { class: "overview-meta" },
      el("p", { class: "section-title", text: "Your match" }),
      el("div", { class: "role-line" },
        el("h2", { text: d.matched_role.title }),
        d.matched_role.title.toLowerCase() !== d.target_role.toLowerCase()
          ? chip(`matched from “${d.target_role}”`, "chip-muted") : null),
      el("div", { class: "chips" },
        d.role_source === "generated" ? chip("✦ AI-generated role profile", "chip-warn") : null,
        chip(levelLabel, "chip-muted"),
        p.years_experience ? chip(`${p.years_experience} yrs experience`, "chip-muted") : null,
        chip(d.mode === "gemini" ? "Analysed by Gemini" : "Offline analysis", "chip-muted")),
      el("p", { class: "summary", text: d.plan.summary }),
      d.alternative_roles.length
        ? el("p", { class: "muted small" }, "Also close: ",
            d.alternative_roles.map((r, i) => [i ? ", " : "", `${r.title} (${Math.round(r.confidence * 100)}%)`]))
        : null));

  const skills = el("div", { class: "grid-2" },
    el("div", { class: "card" },
      el("p", { class: "section-title", text: "Skills you have" }),
      skillGroup("Relevant to this role", d.matched_skills, "chip-good", "None of the role's listed skills were found yet."),
      skillGroup("Other strengths", d.extra_skills, "chip-muted", "—")),
    el("div", { class: "card" },
      el("p", { class: "section-title", text: "Skill gaps" }),
      skillGroup("Missing core skills", d.missing_core, "chip-bad", "None. You cover every core skill."),
      skillGroup("Nice to have", d.missing_nice, "chip-warn", "None. You have them all.")));

  const plan = el("div", { class: "card" },
    el("p", { class: "section-title", text: "Your learning plan" }),
    el("ol", { class: "timeline" }, d.plan.weeks.map((w) =>
      el("li", { class: "week" },
        el("div", { class: "week-num" }, "WEEK", el("b", { text: String(w.week) })),
        el("div", { class: "week-body" },
          el("h3", { text: w.focus }),
          el("ul", {}, w.tasks.map((t) => el("li", { text: t }))))))));

  const resources = d.resources.length ? el("div", { class: "card" },
    el("p", { class: "section-title", text: "Learning resources" }),
    el("div", { class: "res-grid" }, d.resources.map((r) =>
      el("div", { class: "res" },
        el("h3", { text: r.skill }),
        el("p", { class: "muted small", text: r.why }),
        el("ul", {}, r.links.map((l) => el("li", {}, el("a", { href: l.url, target: "_blank", rel: "noopener noreferrer", text: l.title })))),
        r.practice ? el("div", { class: "practice" }, el("strong", { text: "Practice: " }), r.practice) : null)))) : null;

  const extras = el("div", { class: "grid-2" },
    el("div", { class: "card" },
      el("p", { class: "section-title", text: "Portfolio projects" }),
      d.plan.projects.map((pr) => el("div", { class: "project" },
        el("h3", { text: pr.title }),
        el("p", { class: "muted small", text: pr.description }),
        el("div", { class: "chips" }, pr.skills.map((s) => chip(s, d.missing_core.includes(s) || d.missing_nice.includes(s) ? "chip-warn" : "chip-muted")))))),
    el("div", { class: "card" },
      el("p", { class: "section-title", text: "Interview tips" }),
      el("ul", { class: "tips" }, d.plan.interview_tips.map((t) => el("li", { text: t })))));

  const trace = el("div", { class: "card" },
    el("p", { class: "section-title", text: `How this was generated · LangGraph run · ${d.trace.length} steps` }),
    el("div", { class: "trace" }, d.trace.map((t) =>
      el("div", { class: "trace-step" },
        el("span", { class: "ms", text: `${t.ms} ms` }),
        el("code", { text: t.node }),
        el("p", { text: t.detail })))));

  const notice = d.notice
    ? el("div", { class: "notice", role: "status" }, el("span", { class: "notice-icon", text: d.role_source === "generated" ? "✦" : "!" }), el("span", { text: d.notice }))
    : null;

  out.replaceChildren(...[notice, overview, skills, plan, resources, extras, trace].filter(Boolean));
  out.hidden = false;
  out.scrollIntoView({ behavior: "smooth", block: "start" });
}

loadMeta();
