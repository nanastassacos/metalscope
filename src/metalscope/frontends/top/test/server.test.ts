import assert from "node:assert/strict";
import { test } from "node:test";
import { DS4_URL, LLAMA_URL, type Server, nextServer, readAt, readsFor, servers, shownModelOf, watchedOf } from "../server.ts";

const omlx = { base: "http://127.0.0.1:8008", key: "" };

test("servers: oMLX's, ds4's then llama.cpp's; a name or a known address starts there; another address is added under its host", () => {
	assert.deepEqual(servers(undefined, omlx), { list: [{ name: "omlx", base: omlx.base }, { name: "ds4", base: DS4_URL }, { name: "llama", base: LLAMA_URL }], at: -1 });
	assert.equal(servers("ds4", omlx).at, 1);
	assert.equal(servers(DS4_URL + "/", omlx).at, 1);
	const other = servers("http://10.0.0.2:8011/", omlx);
	assert.equal(servers("llama", omlx).at, 2);
	assert.equal(other.at, 3);
	assert.deepEqual(other.list[3], { name: "10.0.0.2:8011", base: "http://10.0.0.2:8011" });
	assert.throws(() => servers("vllm", omlx), /no server named vllm: omlx, ds4, llama or a URL/);
});

const at = (name: string, base: string, up: boolean, status?: any): Server => ({ name, base, up, ...(status && { status }) });

test("readsFor: a stopped server's saved replies read from one that answers on its host, for a known engine; none while it answers or streams", () => {
	const omlxUp = at("omlx", "http://127.0.0.1:8008", true), ds4 = at("ds4", DS4_URL, false), llama = at("llama", LLAMA_URL, false);
	assert.deepEqual(readsFor([omlxUp, ds4, llama], [true, false, false]), [undefined, omlxUp.base, omlxUp.base]);
	assert.deepEqual(readsFor([at("omlx", omlxUp.base, false), ds4, llama], [false, false, false]), [undefined, undefined, undefined]);   // none up
	assert.deepEqual(readsFor([omlxUp, ds4], [true, true]), [undefined, undefined]);              // its stream connected (writing: not probed)
	assert.deepEqual(readsFor([at("omlx", omlxUp.base, false), at("ds4", DS4_URL, true)], [false, true]), [DS4_URL, undefined]);   // the other way
	// Another host's server is not read from the local one; an address whose status never came has no engine.
	const far = at("10.0.0.2:8011", "http://10.0.0.2:8011", false), near = at("127.0.0.1:9000", "http://127.0.0.1:9000", false);
	assert.deepEqual(readsFor([omlxUp, far, near], [true, false, false]), [undefined, undefined, undefined]);
	near.status = { engine: "llama" };
	assert.deepEqual(readsFor([omlxUp, far, near], [true, false, false]), [undefined, undefined, omlxUp.base]);
});

test("readAt: at its own address; stopped, at the reading server's, its engine's sessions and replies", () => {
	const ds4 = at("ds4", DS4_URL, false);
	assert.deepEqual(readAt(ds4, undefined, "/api/sessions?last=5"), [DS4_URL, "/api/sessions?last=5"]);
	assert.deepEqual(readAt(ds4, "http://o", "/api/sessions?last=5"), ["http://o", "/api/sessions?last=5&engine=ds4"]);
	assert.deepEqual(readAt(ds4, "http://o", "/api/replies?last=5&conversation=c"), ["http://o", "/api/replies?last=5&conversation=c&engine=ds4"]);
	assert.deepEqual(readAt(ds4, "http://o", "/api/traces/T/events"), ["http://o", "/api/traces/T/events"]);
	assert.equal(readAt(at("box", "http://127.0.0.1:9000", false, { engine: "llama" }), "http://o", "/api/sessions?last=1")[1], "/api/sessions?last=1&engine=llama");
});

test("nextServer: ctrl+n's next in order, a stopped one too, wrapping; none while none answers", () => {
	const list = [at("omlx", "a", false), at("ds4", "b", true), at("llama", "c", false)];
	assert.deepEqual([0, 1, 2].map((i) => nextServer(list, i)), [1, 2, 0]);
	list[1].up = false;
	assert.equal(nextServer(list, 0), undefined);
});

test("shownModelOf and watchedOf: the shown reply's model, else the server's first; watched where loaded or none is, else the first; none stopped", () => {
	const s = at("omlx", "a", true, { models: [{ name: "org/Flash" }, { name: "Mini" }] });
	assert.equal(shownModelOf(s, "org/Mini"), "Mini");
	assert.equal(shownModelOf(s), "Flash");
	assert.equal(watchedOf(s, false, "org/Mini"), "Mini");
	assert.equal(watchedOf(s, false, "Gone"), "Flash");                      // a saved reply's model not loaded
	assert.equal(watchedOf(s, true, "Mini"), "");
	assert.equal(watchedOf(at("omlx", "a", true, { models: [] }), false, "org/Gone"), "Gone");   // nothing loaded: the shown reply's
	assert.equal(watchedOf(at("ds4", "b", true), false), "");
});
