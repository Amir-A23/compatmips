// Three reciprocal recommender domains modeled with the same primitives:
//   1. Housemates (two-way age bounds, lease-window overlap, split conflict masks)
//   2. Jobs & Candidates (salary band overlap, two-way commute radii, multi-gate conjunction)
//   3. Mentoring (non-spatial schema, global cross-shard merge, explain diagnostics)
//
// Run (after building `.wasm`):  node examples/domains.mjs

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { CompatMips } from "../js/compatmips.mjs";

const wasm = await readFile(
  new URL("../target/wasm32-unknown-unknown/release/compatmips.wasm", import.meta.url),
);
const engine = await CompatMips.create(wasm, { seed: 101n });

const pad32 = (vals) => {
  const out = new Array(32).fill(0);
  vals.forEach((v, i) => {
    out[i] = v;
  });
  return out;
};

// ---------------------------------------------------------------------------
// 1. Housemates: 2 gates (household gender rule AND language), 4 spans
//    (rent, move-in date window, candidate age, candidate accepted age range),
//    and split conflict masks (smoking = hard exclude, pets = soft penalty).
// ---------------------------------------------------------------------------
{
  const schema = { dims: 32, gates: 2, spans: 4, geo: true };
  const shard = engine.createShard(schema);

  const SMOKE = 1n << 0n;
  const PETS = 1n << 1n;
  const LANG_EN = 0b01;
  const LANG_FR = 0b10;

  const claraId = "00000000-0000-0000-0000-000000000001"; // clean match
  const daveId = "00000000-0000-0000-0000-000000000002"; // has cat (soft penalty)
  const erinId = "00000000-0000-0000-0000-000000000003"; // smokes (hard excluded)

  engine.load(shard, [
    {
      id: claraId,
      dims: pad32([80, 40]),
      has: 0n,
      rejects: SMOKE,
      gates: [
        { groups: 0b01, accepts: 0b01 },
        { groups: LANG_EN | LANG_FR, accepts: LANG_EN },
      ],
      // rent=1100, move-in=[day 150, day 190], age=29, accepts age=[25, 35]
      spans: [1100, [150, 190], 29, [25, 35]],
      geo: [5_150_700, -12_700],
    },
    {
      id: daveId,
      dims: pad32([95, 50]), // higher raw lifestyle score, but has a pet
      has: PETS,
      rejects: 0n,
      gates: [
        { groups: 0b01, accepts: 0b01 },
        { groups: LANG_EN, accepts: LANG_EN },
      ],
      spans: [1250, [165, 210], 31, [24, 36]],
      geo: [5_151_200, -13_000],
    },
    {
      id: erinId,
      dims: pad32([120, 60]),
      has: SMOKE,
      rejects: 0n,
      gates: [
        { groups: 0b01, accepts: 0b01 },
        { groups: LANG_EN, accepts: LANG_EN },
      ],
      spans: [1000, [150, 200], 27, [22, 32]],
      geo: [5_150_900, -12_500],
    },
  ]);

  // Viewer: age 27, wants flatmates aged [26, 34], budget <= 1300, move-in [160, 180],
  // refuses smoking outright and penalizes pets by 100 points.
  const hits = engine.search({
    k: 5,
    query: pad32([2, 1]),
    shards: [shard],
    gates: [
      { groups: 0b01, accepts: 0b01 },
      { groups: LANG_EN, accepts: LANG_EN },
    ],
    spans: [{ max: 1300 }, [160, 180], [26, 34], 27],
    conflict: {
      has: 0n,
      rejects: SMOKE | PETS,
      excludeMask: SMOKE,
      penaltyMask: PETS,
      penalty: 100,
    },
    location: [5_150_800, -12_800],
    radiusM: 5_000,
  });

  // Clara scores 80*2 + 40*1 = 200; Dave scores 95*2 + 50*1 - 100 = 140; Erin is excluded.
  assert.deepEqual(hits, [
    { id: claraId, score: 200 },
    { id: daveId, score: 140 },
  ]);
  engine.dropShard(shard);
}

// ---------------------------------------------------------------------------
// 2. Jobs & Candidates: 1-slot salary band overlap + two-way commute radius
// ---------------------------------------------------------------------------
{
  const schema = { dims: 32, gates: 2, spans: 2, geo: true };
  const shard = engine.createShard(schema);

  const ROLE_CANDIDATE = 0b01;
  const ROLE_JOB = 0b10;
  const VISA_CITIZEN = 0b01;
  const VISA_SPONSORED = 0b10;

  const jobNearId = "00000000-0000-0000-0000-000000000011";
  const jobStrictRadiusId = "00000000-0000-0000-0000-000000000012";

  engine.load(shard, [
    {
      id: jobNearId,
      dims: pad32([70]),
      // Job accepts candidates; requires citizen or sponsored; offers [$145k, $175k]; needs [3, 7] yrs exp.
      gates: [
        { groups: ROLE_JOB, accepts: ROLE_CANDIDATE },
        { groups: VISA_CITIZEN | VISA_SPONSORED, accepts: VISA_CITIZEN | VISA_SPONSORED },
      ],
      spans: [[145_000, 175_000], [3, 7]],
      geo: { lat: 3_777_500, lng: -12_241_900, maxRadiusM: 30_000 },
    },
    {
      id: jobStrictRadiusId,
      dims: pad32([100]),
      gates: [
        { groups: ROLE_JOB, accepts: ROLE_CANDIDATE },
        { groups: VISA_CITIZEN, accepts: VISA_CITIZEN },
      ],
      spans: [[150_000, 190_000], [4, 10]],
      // On-call role ~11 km away that requires living within 5 km of the site!
      geo: { lat: 3_787_500, lng: -12_241_900, maxRadiusM: 5_000 },
    },
  ]);

  // Candidate willing to commute 25 km, asking [$160k, $190k], with 5 years experience.
  const jobQuery = {
    k: 5,
    query: pad32([1]),
    shards: [shard],
    gates: [
      { groups: ROLE_CANDIDATE, accepts: ROLE_JOB },
      { groups: VISA_CITIZEN, accepts: VISA_CITIZEN | VISA_SPONSORED },
    ],
    spans: [[160_000, 190_000], 5],
    location: [3_777_500, -12_241_900],
    radiusM: 25_000,
  };

  const hits = engine.search(jobQuery);
  assert.deepEqual(hits.map((h) => h.id), [jobNearId]);

  const rejectedExplain = engine.explain(shard, jobStrictRadiusId, jobQuery);
  assert.equal(rejectedExplain.eligible, false);
  assert.equal(rejectedExplain.distancePassed, false, "rejected by job's 5 km on-call radius");
  engine.dropShard(shard);
}

// ---------------------------------------------------------------------------
// 3. Mentoring: geo = false schema + Global vs Priority sharding across cohorts
// ---------------------------------------------------------------------------
{
  const schema = { dims: 32, gates: 2, spans: 1, geo: false };
  const orgShard = engine.createShard(schema);
  const communityShard = engine.createShard(schema);

  const MENTOR = 0b01;
  const MENTEE = 0b10;
  const TRACK_SYSTEMS = 0b01;

  const internalMentor = "00000000-0000-0000-0000-000000000021";
  const externalMentor = "00000000-0000-0000-0000-000000000022";

  engine.load(orgShard, [
    {
      id: internalMentor,
      dims: pad32([60]),
      gates: [
        { groups: MENTOR, accepts: MENTEE },
        { groups: TRACK_SYSTEMS, accepts: TRACK_SYSTEMS },
      ],
      spans: [[-2, 3]], // UTC-2 .. UTC+3 overlap hours
    },
  ]);
  engine.load(communityShard, [
    {
      id: externalMentor,
      dims: pad32([95]),
      gates: [
        { groups: MENTOR, accepts: MENTEE },
        { groups: TRACK_SYSTEMS, accepts: TRACK_SYSTEMS },
      ],
      spans: [[0, 5]],
    },
  ]);

  const base = {
    k: 1,
    query: pad32([1]),
    shards: [orgShard, communityShard],
    gates: [
      { groups: MENTEE, accepts: MENTOR },
      { groups: TRACK_SYSTEMS, accepts: TRACK_SYSTEMS },
    ],
    spans: [[1, 4]],
  };

  // Priority prefers internal org mentors first; Global picks the highest-scoring mentor overall.
  assert.equal(engine.search({ ...base, shardMode: "priority" })[0].id, internalMentor);
  assert.equal(engine.search({ ...base, shardMode: "global" })[0].id, externalMentor);

  engine.dropShard(orgShard);
  engine.dropShard(communityShard);
}

engine.destroy();
console.log("domains.mjs: housemates, jobs, and mentoring checks passed");
