import assert from "node:assert/strict";
import { test } from "node:test";
import { DS4_URL, LLAMA_URL, servers } from "../server.ts";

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
