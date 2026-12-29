export function normalizeWorkerUrl(rawUrl) {
    if (!rawUrl || typeof rawUrl !== "string") {
        return "";
    }

    const trimmed = rawUrl.trim();
    if (!trimmed) {
        return "";
    }

    const withProtocol = /^https?:\/\//i.test(trimmed) ? trimmed : `http://${trimmed}`;

    try {
        const parsed = new URL(withProtocol);
        if (parsed.pathname === "/") {
            parsed.pathname = "";
        }
        return parsed.toString().replace(/\/$/, "");
    } catch (error) {
        return withProtocol.replace(/\/$/, "");
    }
}

/** An address without its "user:password@", for text people can see. */
export function withoutLogin(address) {
    return String(address || "").replace(/^(https?:\/\/)?.*@/i, "$1");
}

/**
 * Split a typed address into host and port. A "user:password" typed before the
 * host is returned separately as `login`, percent-encoded for use in a URL.
 */
export function parseHostInput(value) {
    if (!value) {
        return { host: "", port: null };
    }

    let cleaned = value.trim().replace(/^https?:\/\//i, "");
    cleaned = cleaned.split("/")[0];
    const at = cleaned.lastIndexOf("@");
    // These end the login early when a URL is parsed; URL encodes the rest.
    const typedLogin = cleaned.slice(0, Math.max(at, 0)).replace(/[?#\\]/g, encodeURIComponent);
    cleaned = cleaned.slice(at + 1);
    const withLogin = (parsed, login) => (login ? { ...parsed, login } : parsed);
    // A bare IPv6 address needs brackets inside a URL.
    if (!cleaned.startsWith("[") && cleaned.split(":").length > 2) {
        cleaned = `[${cleaned}]`;
    }
    try {
        const url = new URL(`http://${typedLogin ? `${typedLogin}@` : ""}${cleaned}`);
        const port = url.port ? parseInt(url.port, 10) : null;
        const login = url.password ? `${url.username}:${url.password}` : url.username;
        return withLogin({
            host: url.hostname || cleaned,
            port: Number.isFinite(port) ? port : null,
        }, login);
    } catch (error) {
        return withLogin({ host: cleaned, port: null }, typedLogin);
    }
}

export function buildWorkerWebSocketUrl(workerUrl) {
    const normalized = normalizeWorkerUrl(workerUrl);
    const wsBase = normalized.replace(/^http:\/\//i, "ws://").replace(/^https:\/\//i, "wss://");
    return `${wsBase}/distributed/worker_ws`;
}

export function getMasterUrl(config, windowLocation = window.location, log = null) {
    const masterHost = config?.master?.host;
    if (masterHost) {
        const configuredHost = masterHost;

        // If the configured host already includes protocol, use as-is.
        if (configuredHost.startsWith("http://") || configuredHost.startsWith("https://")) {
            return configuredHost;
        }

        // For domain names (not IPs), default to HTTPS.
        const isIP = /^(\d{1,3}\.){3}\d{1,3}$/.test(configuredHost);
        const isLocalhost = configuredHost === "localhost" || configuredHost === "127.0.0.1";

        if (!isIP && !isLocalhost && configuredHost.includes(".")) {
            return `https://${configuredHost}`;
        }

        const protocol = windowLocation.protocol || "http:";
        const port = windowLocation.port || (protocol === "https:" ? "443" : "80");
        if ((protocol === "https:" && port === "443") || (protocol === "http:" && port === "80")) {
            return `${protocol}//${configuredHost}`;
        }
        return `${protocol}//${configuredHost}:${port}`;
    }

    const hostname = windowLocation.hostname;
    if (hostname !== "localhost" && hostname !== "127.0.0.1") {
        return windowLocation.origin;
    }

    if (typeof log === "function") {
        log(
            "No master host configured - remote workers won't be able to connect. Master host should be auto-detected on startup.",
            "debug",
        );
    }
    return windowLocation.origin;
}
