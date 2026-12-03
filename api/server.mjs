import http from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const API_KEY = process.env.TOKENHUB_API_KEY || await readLocalKey();
const PORT = Number(process.env.PORT || 4173);
const API_ROOT = 'https://tokenhub.tencentmaas.com/v1/wand/mureka-music';
const ALLOWED_ORIGINS = (process.env.ALLOWED_ORIGIN || 'https://abqus.github.io,http://localhost:4173,http://127.0.0.1:4173').split(',').map(x => x.trim()).filter(Boolean);
const MIME = { '.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'text/javascript; charset=utf-8','.mjs':'text/javascript; charset=utf-8','.json':'application/json; charset=utf-8','.png':'image/png','.jpg':'image/jpeg','.jpeg':'image/jpeg','.svg':'image/svg+xml','.webp':'image/webp','.mp3':'audio/mpeg' };

async function readLocalKey() {
  try {
    const text = await readFile(path.join(ROOT, 'api', '.env'), 'utf8');
    const line = text.split(/\r?\n/).find(row => /^\s*TOKENHUB_API_KEY\s*=/.test(row));
    return line?.slice(line.indexOf('=') + 1).trim().replace(/^['"]|['"]$/g, '') || '';
  } catch { return ''; }
}

function send(res, status, data, headers = {}) {
  res.writeHead(status, { 'Content-Type':'application/json; charset=utf-8', 'Cache-Control':'no-store', ...headers });
  res.end(JSON.stringify(data));
}

async function readJson(req) {
  let raw = '';
  for await (const chunk of req) {
    raw += chunk;
    if (raw.length > 20000) throw Object.assign(new Error('请求内容过长'), { status:413 });
  }
  try { return JSON.parse(raw || '{}'); }
  catch { throw Object.assign(new Error('请求格式不是有效 JSON'), { status:400 }); }
}

function shortText(value, max) { return typeof value === 'string' ? value.trim().slice(0, max) : ''; }

async function generate(req, res) {
  if (!API_KEY) return send(res, 503, { error:'还没有配置 TOKENHUB_API_KEY。请在 api/.env 中填写 API Key，然后重启服务。' });
  const input = await readJson(req);
  const mode = ['auto','lyrics','instrumental'].includes(input.mode) ? input.mode : 'auto';
  const style = ['pop','rock','jazz','r&b','edm','ambient','folk','latin','k-pop','j-pop','house','gospel','lo-fi'].includes(input.style) ? input.style : 'pop';
  const mood = shortText(input.mood, 280);
  const prompt = shortText(input.prompt, mode === 'instrumental' ? 900 : 1700);
  const lyrics = shortText(input.lyrics, 5000);
  const count = Math.min(2, Math.max(1, Number(input.count) || 1));
  const durationLabel = ({ short:'约 1 分钟', medium:'约 2 分钟', long:'约 3 分钟' })[input.duration] || '约 2 分钟';
  const voice = input.voice === 'male' ? 'male vocal' : input.voice === 'female' ? 'female vocal' : 'natural vocal';
  const details = [mood, `目标时长 ${durationLabel}（时长仅作创作参考）`].filter(Boolean).join(', ');
  let endpoint, payload;

  if (mode === 'lyrics') {
    if (!lyrics) return send(res, 400, { error:'请先填写歌词。' });
    endpoint = `${API_ROOT}/generation`;
    payload = { model:'mureka-music-v9', lyrics, prompt:[style, details, input.voice === 'any' ? '' : voice].filter(Boolean).join(', '), n:count };
    if (input.voice === 'male' || input.voice === 'female') payload.gender = input.voice;
  } else if (mode === 'instrumental') {
    if (!prompt) return send(res, 400, { error:'请描述想生成的纯音乐。' });
    endpoint = `${API_ROOT}/instrumental-generation`;
    payload = { model:'mureka-music-v9', prompt:[prompt, style, details, 'instrumental, no vocals'].filter(Boolean).join(', '), n:count };
  } else {
    if (!prompt) return send(res, 400, { error:'请描述歌曲主题或画面。' });
    endpoint = `${API_ROOT}/easy-generation`;
    payload = { model:'mureka-music-v9', prompt:[prompt, details, input.voice === 'any' ? '' : voice].filter(Boolean).join(', '), styles:[style], n:count };
  }

  let upstream;
  try {
    upstream = await fetch(endpoint, { method:'POST', headers:{ Authorization:`Bearer ${API_KEY}`, 'Content-Type':'application/json' }, body:JSON.stringify(payload), signal:AbortSignal.timeout(180000) });
  } catch (error) {
    return send(res, 502, { error:error.name === 'TimeoutError' ? '音乐生成服务响应超时，请稍后重试。' : '暂时无法连接音乐生成服务。' });
  }
  let data;
  try { data = await upstream.json(); } catch { return send(res, 502, { error:'音乐服务返回了无法识别的内容。' }); }
  if (!upstream.ok) {
    const message = data?.error?.message || data?.message || data?.failed_reason || `音乐服务请求失败（HTTP ${upstream.status}）`;
    return send(res, upstream.status === 401 ? 502 : upstream.status, { error:String(message).slice(0,500), request_id:data?.request_id });
  }
  const tracks = (Array.isArray(data.choices) ? data.choices : []).filter(x => x && (x.url || x.flac_url)).map(x => ({ url:x.url || '', flac_url:x.flac_url || '', duration:x.duration || 0 }));
  if (!tracks.length) return send(res, 502, { error:data.failed_reason || '音乐服务没有返回可用音频。', request_id:data.request_id });
  send(res, 200, { tracks, id:data.id, request_id:data.request_id, watermarked:Boolean(data.watermarked), status:data.status });
}

async function staticFile(req, res, pathname) {
  let decoded;
  try { decoded = decodeURIComponent(pathname); } catch { return send(res,400,{error:'无效路径'}); }
  const requested = decoded === '/' ? '/index.html' : decoded;
  const target = path.resolve(ROOT, `.${requested}`);
  if (target !== ROOT && !target.startsWith(ROOT + path.sep)) return send(res,403,{error:'禁止访问'});
  try {
    if (!(await stat(target)).isFile()) return send(res,404,{error:'文件不存在'});
    const body = await readFile(target);
    res.writeHead(200, { 'Content-Type':MIME[path.extname(target).toLowerCase()] || 'application/octet-stream', 'X-Content-Type-Options':'nosniff' });
    res.end(body);
  } catch { send(res,404,{error:'文件不存在'}); }
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
  const origin = req.headers.origin;
  if (origin && ALLOWED_ORIGINS.includes(origin)) {
    res.setHeader('Access-Control-Allow-Origin', origin);
    res.setHeader('Vary', 'Origin');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  }
  if (req.method === 'OPTIONS' && url.pathname === '/api/generate') {
    res.writeHead(204);
    res.end();
    return;
  }
  if (req.method === 'POST' && url.pathname === '/api/generate') {
    try { await generate(req,res); } catch (error) { send(res,error.status || 500,{error:error.status ? error.message : '服务处理请求时出现问题。'}); }
    return;
  }
  if (req.method === 'GET' || req.method === 'HEAD') return staticFile(req,res,url.pathname);
  send(res,405,{error:'不支持此请求方式'},{Allow:'GET, HEAD, POST'});
});

server.listen(PORT, () => console.log(`Coursework site running at http://localhost:${PORT}`));
