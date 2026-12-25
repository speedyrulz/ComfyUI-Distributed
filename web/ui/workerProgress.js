// How far a worker is: one line and a thin bar on its card, below the info row.
// The line keeps its height while the worker is busy, so the cards below do not
// move. All server text is set as textContent.

// Job states a serverless card can give an elapsed time for.
export const RUNNING_STATES = ["RUNNING", "PROCESSING", "IN_PROGRESS"];
export const QUEUED_STATES = ["WAITING", "IN_QUEUE", "QUEUED", "PENDING"];

function hoursAndMinutes(minutes) {
    return `${Math.floor(minutes / 60)} h${minutes % 60 ? ` ${minutes % 60} min` : ""}`;
}

function formatTimeLeft(milliseconds) {
    const seconds = Math.round(milliseconds / 1000);
    if (seconds < 20) return `${seconds} s`;
    if (seconds < 90) return `${Math.round(seconds / 5) * 5} s`;
    const minutes = Math.round(seconds / 60);
    return minutes < 90 ? `${minutes} min` : hoursAndMinutes(minutes);
}

function formatElapsed(milliseconds) {
    const seconds = Math.floor(milliseconds / 1000);
    if (seconds < 60) return `${seconds} s`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
    return hoursAndMinutes(Math.floor(seconds / 60));
}

// A shorter time than this is over before anyone has read it.
function timeLeft(milliseconds) {
    return Number.isFinite(milliseconds) && milliseconds >= 1000 ? `about ${formatTimeLeft(milliseconds)} left` : "";
}

/**
 * The parts of the line: what (may be cut off), count, time, how much is done, and the whole story as a tooltip.
 * `work` is what the master counts, `node` what the worker said `ageMs` ago; null when there is nothing to say.
 */
export function describeProgress(work, node, { ageMs = 0, busy = false, where = "on this worker" } = {}) {
    const running = typeof node?.name === "string" ? node.name : "";
    const steps = Number.isFinite(node?.value) && node.max > 1 ? `${node.value}/${node.max}` : "";
    if (work?.kind === "tiles" || work?.kind === "images") {
        const tiles = work.kind === "tiles";
        const time = timeLeft(work.left_ms);
        let title = `${work.done} of ${work.total} ${work.kind} ${tiles ? "rendered" : "done"}, ${work.here} ${where}`;
        if (time) title += `; ${time} for this upscale`;
        if (running && !tiles) title += `. Now: ${running}${steps ? ` ${steps}` : ""}`;
        return {
            what: "",
            count: `${work.done}/${work.total} ${work.kind}`,
            here: `, ${work.here} here`,
            time: time || (!tiles && steps ? `step ${steps}` : ""),
            fraction: work.done / work.total,
            title,
        };
    }
    if (running) {
        // The estimate is as old as the worker's answer.
        const left = steps ? timeLeft(node.left_ms - (Number(ageMs) || 0)) : "";
        return {
            what: running,
            count: steps,
            time: left,
            fraction: steps ? node.value / node.max : null,
            title: `${running}${steps ? `, step ${steps}` : ""}${left ? `; ${left} in this pass, not the whole run` : ""}`,
        };
    }
    // With something still queued the worker may be needed again.
    if (work?.kind === "delivered" && !busy) {
        return { what: "Results sent", count: "", time: "", fraction: 1,
            title: "This worker has sent its results; the run is not finished yet." };
    }
    return null;
}

/** For a serverless pool: how long the oldest running job has run, or else how long the oldest queued one has waited. */
export function describeElapsed(jobs) {
    for (const [label, states] of [["running", RUNNING_STATES], ["queued", QUEUED_STATES]]) {
        const times = jobs
            .filter((job) => states.includes(String(job.status).trim().toUpperCase()) && Number.isFinite(job.phase_ms))
            .map((job) => job.phase_ms);
        if (!times.length) continue;
        const longest = Math.max(...times);
        if (longest < 1000) return null;
        const elapsed = formatElapsed(longest);
        if (times.length === 1) {
            const what = `${label === "running" ? "Running" : "Queued"} for ${elapsed}`;
            return { what, fraction: null, title: what };
        }
        // In pieces, so that a narrow card can leave the middle out: "Longest 59 min 59 s".
        return { count: "Longest", here: ` ${label} for`, rest: ` ${elapsed}`, fraction: null,
            title: `Longest ${label} for ${elapsed}` };
    }
    return null;
}

function fill(box, parts) {
    const [line, bar] = box.children;
    const [what, count, here, rest, time] = line.children;
    what.textContent = parts?.what ?? "";
    count.textContent = parts?.count ?? "";
    here.textContent = parts?.here ?? "";
    rest.textContent = parts?.rest ?? "";
    time.textContent = parts?.time ?? "";
    box.title = parts?.title ?? "";
    const known = Number.isFinite(parts?.fraction);
    bar.classList.toggle("dist-worker-progress__bar--known", known);
    bar.children[0].style.width = known ? `${Math.min(1, Math.max(0, parts.fraction)) * 100}%` : "0";
}

/** `id` is a worker's id or "master". A busy card with nothing to say keeps its line, empty. */
export function showProgress(id, parts, busy) {
    const box = document.getElementById(`worker-progress-${id}`);
    if (!box) return;
    const shown = Boolean(parts) || (busy && box.classList.contains("dist-worker-progress--shown"));
    box.classList.toggle("dist-worker-progress--shown", shown);
    fill(box, parts);
}

export function createProgress(id) {
    const add = (parent, part) => {
        const element = document.createElement("div");
        element.className = `dist-worker-progress__${part}`;
        parent.appendChild(element);
        return element;
    };
    const box = document.createElement("div");
    box.id = `worker-progress-${id}`;
    box.className = "dist-worker-progress";
    const line = add(box, "line");
    ["what", "count", "here", "rest", "time"].forEach((part) => add(line, part));
    const bar = add(box, "bar");
    bar.setAttribute("aria-hidden", "true");
    add(bar, "fill");
    return box;
}
