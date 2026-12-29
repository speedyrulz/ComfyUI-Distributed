import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
    buildWorkerWebSocketUrl,
    getMasterUrl,
    normalizeWorkerUrl,
    parseHostInput,
    withoutLogin,
} from "../../web/urlUtils.js";


// ---------------------------------------------------------------------------
// normalizeWorkerUrl
// ---------------------------------------------------------------------------

describe("normalizeWorkerUrl", () => {
    it("returns empty string for empty input", () => {
        expect(normalizeWorkerUrl("")).toBe("");
    });

    it("returns empty string for null input", () => {
        expect(normalizeWorkerUrl(null)).toBe("");
    });

    it("returns empty string for non-string input", () => {
        expect(normalizeWorkerUrl(42)).toBe("");
    });

    it("preserves https protocol", () => {
        expect(normalizeWorkerUrl("https://example.com")).toBe("https://example.com");
    });

    it("strips trailing slash", () => {
        expect(normalizeWorkerUrl("http://example.com/")).toBe("http://example.com");
    });

    it("prepends http when protocol is missing", () => {
        const result = normalizeWorkerUrl("worker.local:8188");
        expect(result).toMatch(/^http:\/\//);
    });

    it("trims leading and trailing whitespace", () => {
        expect(normalizeWorkerUrl("  http://example.com  ")).toBe("http://example.com");
    });
});


// ---------------------------------------------------------------------------
// parseHostInput
// ---------------------------------------------------------------------------

describe("parseHostInput", () => {
    it("returns empty host and null port for null", () => {
        expect(parseHostInput(null)).toEqual({ host: "", port: null });
    });

    it("returns empty host and null port for empty string", () => {
        expect(parseHostInput("")).toEqual({ host: "", port: null });
    });

    it("parses hostname without port", () => {
        const result = parseHostInput("worker.example.com");
        expect(result.host).toBe("worker.example.com");
        expect(result.port).toBeNull();
    });

    it("parses hostname with port", () => {
        const result = parseHostInput("worker.example.com:9000");
        expect(result.host).toBe("worker.example.com");
        expect(result.port).toBe(9000);
    });

    it("strips http:// protocol prefix", () => {
        const result = parseHostInput("http://worker.example.com:8188");
        expect(result.host).toBe("worker.example.com");
        expect(result.port).toBe(8188);
    });

    it("strips https:// protocol prefix", () => {
        const result = parseHostInput("https://worker.example.com");
        expect(result.host).toBe("worker.example.com");
        expect(result.port).toBeNull();
    });

    it("ignores path after host:port", () => {
        const result = parseHostInput("worker.example.com:8188/some/path");
        expect(result.host).toBe("worker.example.com");
        expect(result.port).toBe(8188);
    });

    it("adds the brackets a bare IPv6 address needs in a URL", () => {
        expect(parseHostInput("fd00::5")).toEqual({ host: "[fd00::5]", port: null });
        expect(parseHostInput("::1")).toEqual({ host: "[::1]", port: null });
        expect(parseHostInput("[fd00::5]:9000")).toEqual({ host: "[fd00::5]", port: 9000 });
    });

    it("returns a login beside the host, not in it", () => {
        const cases = [
            ["vastai:pw@a-b.trycloudflare.com", "vastai:pw", "a-b.trycloudflare.com", null],
            ["https://vastai:pw@a-b.trycloudflare.com/", "vastai:pw", "a-b.trycloudflare.com", null],
            ["user:pw@10.0.0.2:9000", "user:pw", "10.0.0.2", 9000],
            ["user:pw@fd00::5", "user:pw", "[fd00::5]", null],
            ["token@h", "token", "h", null],
            [":pw@h", ":pw", "h", null],
            // Characters with a meaning in an address are encoded, once.
            ["user:a@b:c#d?e@h:81", "user:a%40b%3Ac%23d%3Fe", "h", 81],
            ["user:a%40b%3Ac%23d%3Fe@h:81", "user:a%40b%3Ac%23d%3Fe", "h", 81],
        ];
        for (const [input, login, host, port] of cases) {
            expect(parseHostInput(input), input).toEqual({ host, port, login });
        }
    });
});

describe("withoutLogin", () => {
    it("removes only the login", () => {
        expect(withoutLogin("user:pw@h.example")).toBe("h.example");
        expect(withoutLogin("https://user:p/w@h.example:81")).toBe("https://h.example:81");
        expect(withoutLogin("h.example")).toBe("h.example");
        expect(withoutLogin(null)).toBe("");
    });
});


// ---------------------------------------------------------------------------
// buildWorkerWebSocketUrl
// ---------------------------------------------------------------------------

describe("buildWorkerWebSocketUrl", () => {
    it("converts http to ws", () => {
        expect(buildWorkerWebSocketUrl("http://worker.local:8188")).toBe(
            "ws://worker.local:8188/distributed/worker_ws"
        );
    });

    it("converts https to wss", () => {
        expect(buildWorkerWebSocketUrl("https://worker.example.com")).toBe(
            "wss://worker.example.com/distributed/worker_ws"
        );
    });
});


// ---------------------------------------------------------------------------
// getMasterUrl
// ---------------------------------------------------------------------------

describe("getMasterUrl", () => {
    const _loc = (hostname, protocol = "http:", port = "8188") => ({
        hostname,
        protocol,
        port,
        origin: `${protocol}//${hostname}${port ? `:${port}` : ""}`,
    });

    it("returns origin when master host not configured and hostname is non-localhost", () => {
        const loc = _loc("192.168.1.10");
        const result = getMasterUrl({}, loc);
        expect(result).toBe(loc.origin);
    });

    it("returns origin for localhost when master host not configured", () => {
        const loc = _loc("127.0.0.1");
        const result = getMasterUrl({}, loc);
        expect(result).toBe(loc.origin);
    });

    it("uses configured master host as-is when it includes http://", () => {
        const config = { master: { host: "http://master.example.com" } };
        const result = getMasterUrl(config, _loc("127.0.0.1"));
        expect(result).toBe("http://master.example.com");
    });

    it("uses configured master host as-is when it includes https://", () => {
        const config = { master: { host: "https://secure.master.com" } };
        const result = getMasterUrl(config, _loc("127.0.0.1"));
        expect(result).toBe("https://secure.master.com");
    });

    it("defaults to https for domain-name master hosts", () => {
        const config = { master: { host: "master.example.com" } };
        const result = getMasterUrl(config, _loc("127.0.0.1"));
        expect(result).toBe("https://master.example.com");
    });

    it("does not force https for IP-address master hosts", () => {
        const config = { master: { host: "192.168.1.100" } };
        const result = getMasterUrl(config, _loc("127.0.0.1"));
        expect(result.startsWith("https://")).toBe(false);
    });

    it("does not force https for localhost master host", () => {
        const config = { master: { host: "localhost" } };
        const result = getMasterUrl(config, _loc("127.0.0.1"));
        expect(result.startsWith("https://")).toBe(false);
    });

    it("accepts null log parameter without throwing", () => {
        const loc = _loc("127.0.0.1");
        expect(() => getMasterUrl({}, loc, null)).not.toThrow();
    });
});
