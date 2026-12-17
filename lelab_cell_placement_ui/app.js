const $ = (id) => document.getElementById(id);
const options = [$("robot"), $("job"), $("step")];
const cells = ["A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3"];
const buttons = new Map();
let status = { active: false, phase: "idle" };
let pending = false;
let compatible = false;
let selectionVersion = 0;

async function request(path, body) {
  const response = await fetch(path, body === undefined ? { cache: "no-store" } : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "LeLab 요청에 실패했습니다.");
  }
  return data;
}

function render() {
  $("options").disabled = pending || status.active;
  $("open").disabled = pending || status.active || !compatible;
  $("stop").disabled = !status.active || status.phase === "stopping";
  for (const [cell, button] of buttons) {
    button.disabled = pending || status.phase !== "ready";
    button.classList.toggle("selected", status.active && status.cell === cell);
  }
  const states = {
    idle: "세션을 열면 좌표를 선택할 수 있어요.",
    loading: "모델을 불러오고 로봇에 연결하는 중입니다.",
    ready: "큐브를 시작 위치에 두고 다음 칸을 선택하세요.",
    moving: `${status.cell} 배치 동작 진행 중`,
    stopping: "동작을 정지하고 로봇 연결을 닫는 중입니다.",
    error: "세션이 중단됐습니다.",
  };
  $("state").textContent = states[status.phase];
  $("device").hidden = !status.device;
  $("device").textContent = status.device === "cuda" ? "추론 장치 · NVIDIA GPU (CUDA)" : "추론 장치 · CPU";
  const result = status.result;
  $("result").textContent = result
    ? `${result.cell} 동작 종료 · ${result.grasped ? "잡기 감지됨" : "잡기 확인 안 됨"} · 재시도 ${result.retries}회`
    : "";
}

async function command(action, body) {
  if (pending && action !== "stop") return;
  pending = true;
  $("error").textContent = "";
  render();
  try {
    status = await request(`/cell-placement/${action}`, body);
    $("error").textContent = status.error ?? "";
  } catch (error) {
    $("error").textContent = error.message;
  } finally {
    pending = false;
    render();
  }
}

for (const cell of cells) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = cell;
  button.addEventListener("click", () => command("move", { cell }));
  buttons.set(cell, button);
  $("board").append(button);
}

function fill(select, entries, preferred) {
  select.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
  if (preferred !== undefined && entries.some(([value]) => value === preferred)) select.value = preferred;
}

async function check() {
  const version = ++selectionVersion;
  compatible = false;
  render();
  if (options.some((select) => !select.value)) {
    $("compatibility").textContent = "로봇을 등록하고 Jobs에서 ACT 모델을 가져오세요.";
    return;
  }
  const params = new URLSearchParams(options.map((select) => [select.id, select.value]));
  $("compatibility").textContent = "체크포인트와 카메라 설정을 확인하는 중입니다.";
  try {
    await request(`/cell-placement/check?${params}`);
    if (version !== selectionVersion) return;
    compatible = true;
    $("compatibility").textContent = "목표 칸 입력과 등록 카메라 설정을 확인했어요.";
  } catch (error) {
    if (version !== selectionVersion) return;
    $("compatibility").textContent = error.message;
  }
  render();
}

async function checkpoints() {
  const version = ++selectionVersion;
  compatible = false;
  fill($("step"), []);
  render();
  if (!$("job").value) return check();
  $("compatibility").textContent = "체크포인트를 불러오는 중입니다.";
  try {
    const data = await request(`/jobs/${encodeURIComponent($("job").value)}/checkpoints`);
    if (version !== selectionVersion) return;
    fill($("step"), [...data.checkpoints].reverse().map(({ step }) =>
      [String(step), step === 0 ? "latest" : String(step)]));
    await check();
  } catch (error) {
    if (version === selectionVersion) $("compatibility").textContent = error.message;
  }
}

$("settings").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!compatible || status.active) return;
  command("session", {
    robot: $("robot").value,
    job: $("job").value,
    step: Number($("step").value),
    attempt_seconds: Number($("seconds").value),
    retries: Number($("retries").value),
    return_home: $("return-home").checked,
  });
});
$("stop").addEventListener("click", () => command("stop", {}));
$("robot").addEventListener("change", check);
$("job").addEventListener("change", checkpoints);
$("step").addEventListener("change", check);

async function poll() {
  try {
    if (!pending) {
      const next = await request("/cell-placement/status");
      if (!pending) {
        status = next;
        if (status.error) $("error").textContent = status.error;
        render();
      }
    }
  } catch (error) {
    $("error").textContent = error.message;
    for (const button of buttons.values()) button.disabled = true;
    $("open").disabled = true;
  } finally {
    setTimeout(poll, 750);
  }
}

render();
poll();
try {
  const [{ robots }, { jobs }] = await Promise.all([request("/robots"), request("/jobs")]);
  fill($("robot"), robots.map(({ name }) => [name, name]), "so-arm-101");
  const models = jobs.filter((job) => job.config?.policy_type === "act" && job.checkpoint_count > 0);
  fill($("job"), models.map(({ id, name }) => [id, name]),
    models.find(({ name }) => name === "act_ttt_9cells_300k")?.id);
  await checkpoints();
} catch (error) {
  $("error").textContent = error.message;
}
