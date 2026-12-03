// A diagnostic importer. Rejected formats are kept raw; never bypass checks.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const {ReplayData} = require('brawlhalla-replay-reader');

const [input, output] = process.argv.slice(2);
if (!input || !output) throw Error('Usage: node parse.cjs REPLAY_DIRECTORY NEW_OUTPUT_DIRECTORY');
fs.mkdirSync(output, {recursive:false});
const report = [];
for (const file of fs.readdirSync(input).filter(f => f.endsWith('.replay')).sort()) {
  const raw = fs.readFileSync(path.join(input, file));
  const sha256 = crypto.createHash('sha256').update(raw).digest('hex');
  try {
    const r = ReplayData.ReadReplay(raw);
    if (r.heroCount < 1 || r.heroCount > 5 || r.entities.length < 2 || r.entities.length > 8 || r.length <= 0)
      throw Error('Invalid or unsupported match metadata');
    for (const [id, events] of Object.entries(r.inputs)) {
      if (!r.entities.some(e => String(e.id) === id)) throw Error('Input entity missing from roster');
      if (events.some((e, i) => !Number.isInteger(e.timestamp) || e.timestamp < 0 ||
          !Number.isInteger(e.inputState) || e.inputState < 0 || e.inputState >= 16384 ||
          (i && e.timestamp < events[i-1].timestamp))) throw Error('Invalid input timeline');
    }
    // Store source metadata locally; do not publish player identifiers.
    fs.writeFileSync(path.join(output, sha256 + '.json'), JSON.stringify({
      source_sha256:sha256, parser:'brawlhalla-replay-reader@1.0.3',
      pixel_alignment_verified:false, timestamp_units_verified:false,
      eligible_for_action_conditioned_training:false, replay:r
    }), {flag:'wx'});
    report.push({file,sha256,parsed:true,version:r.version,players:r.entities.length,
      input_events:Object.values(r.inputs).reduce((sum, x) => sum+x.length,0)});
  } catch(e) {report.push({file,sha256,parsed:false,error:e.message});}
}
const result = {parser:'brawlhalla-replay-reader@1.0.3', files:report.length,
  parsed:report.filter(r => r.parsed).length, report};
fs.writeFileSync(path.join(output,'report.json'),JSON.stringify(result,null,2),{flag:'wx'});
console.log(JSON.stringify({files:result.files,parsed:result.parsed,rejected:result.files-result.parsed}));
