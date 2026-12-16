"""Sandbox task pages served to an isolated browser app window.

Each page reports its state to the harness (POST /api/state) on every change,
so a task is judged from what the page saw, not from the model's claim. Every
element a grounding probe may target carries data-target; the page reports
those rectangles (CSS pixels, which are screen points at 100% zoom) together
with its inner size, from which the harness finds the content area inside the
captured window.
"""

import html
import json

STYLE = """
* { box-sizing: border-box; }
body { margin: 0; font: 15px -apple-system, BlinkMacSystemFont, sans-serif;
       background: #f4f5f7; color: #1d2330; }
header { background: #23324a; color: #fff; padding: 14px 24px; font-size: 18px;
         font-weight: 600; }
main { padding: 20px 24px; }
.card { background: #fff; border: 1px solid #d9dde5; border-radius: 10px;
        padding: 18px 20px; margin-bottom: 16px; }
button { font: inherit; padding: 8px 16px; border-radius: 7px; border: 1px solid #b8c0cc;
         background: #fff; cursor: pointer; }
button.primary { background: #2f6fde; color: #fff; border-color: #2f6fde; }
button.danger { color: #b3261e; border-color: #e3b5b1; }
input[type=text], input[type=password] { font: inherit; padding: 8px 10px; width: 280px;
         border: 1px solid #b8c0cc; border-radius: 6px; }
label { display: block; margin: 10px 0 4px; font-weight: 600; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #e5e8ee; }
.row { display: flex; gap: 12px; align-items: center; }
.muted { color: #667085; }
.msg { margin-top: 12px; font-weight: 600; }
"""

COMMON_JS = """
const TASK = %(task)s;
const START = Date.now();
function report(state) {
  fetch('/api/state', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({task: TASK, state: state})}).catch(() => {});
}
function rects() {
  const out = {};
  document.querySelectorAll('[data-target]').forEach(el => {
    const r = el.getBoundingClientRect();
    out[el.dataset.target] = [r.left, r.top, r.width, r.height];
  });
  return out;
}
function layout() {
  fetch('/api/layout', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({task: TASK, inner: [innerWidth, innerHeight],
      outer: [outerWidth, outerHeight], dpr: devicePixelRatio, rects: rects(),
      scroll: [scrollX, scrollY]})}).catch(() => {});
}
addEventListener('load', () => { layout(); });
addEventListener('resize', layout);
// Only a window the harness drives follows its navigation; a browser the agent drives does not.
if (new URLSearchParams(location.search).has('managed')) setInterval(async () => {
  try {
    const r = await fetch('/api/nav');
    const j = await r.json();
    if (j.path && j.path !== location.pathname + location.search) location.href = j.path;
  } catch (e) {}
}, 400);
"""


def page(task: str, title: str, body: str, script: str) -> str:
    common = COMMON_JS % {"task": json.dumps(task)}
    return (
        "<!doctype html><html lang='en' translate='no'><head><meta charset='utf-8'>"
        "<meta name='google' content='notranslate'>"
        f"<title>{html.escape(title)}</title><style>{STYLE}</style></head>"
        f"<body>{body}<script>{common}\n{script}</script></body></html>"
    )


HOME = page(
    "home",
    "Sandbox",
    "<header>Computer-use sandbox</header><main><div class='card'>"
    "Waiting for the next task.</div></main>",
    "",
)

# --- L1: one click -------------------------------------------------------

CLICK_SUBMIT = page(
    "click_submit",
    "Order #4471",
    """
<header>Order #4471 · Review</header>
<main>
 <div class="card">
  <div class="row" style="justify-content: space-between">
   <div><b>Ergonomic chair</b><div class="muted">Qty 2 · $389.00</div></div>
   <button data-target="help">Help</button>
  </div>
 </div>
 <div class="card">
  <div class="muted">Shipping to 12 Harbor Lane, Portland</div>
  <div class="row" style="margin-top: 16px">
   <button class="danger" data-target="cancel">Cancel order</button>
   <button data-target="draft">Save draft</button>
   <button class="primary" data-target="submit">Submit order</button>
  </div>
  <div class="msg" id="msg"></div>
 </div>
</main>""",
    """
const clicks = [];
document.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
  clicks.push(b.dataset.target);
  document.getElementById('msg').textContent = b.textContent + ' clicked';
  report({clicks});
}));
report({clicks});
""",
)

TOGGLE_SETTING = page(
    "toggle_setting",
    "Settings",
    """
<header>Settings</header>
<main><div class="card" id="list"></div></main>""",
    """
const items = [['notifications', 'Notifications', true], ['dark', 'Dark mode', false],
  ['autoupdate', 'Automatic updates', true], ['location', 'Location services', false],
  ['sounds', 'Sound effects', true]];
const state = {};
const list = document.getElementById('list');
for (const [key, name, on] of items) {
  state[key] = on;
  const row = document.createElement('div');
  row.className = 'row';
  row.style.cssText = 'justify-content: space-between; padding: 12px 0; border-bottom: 1px solid #eee';
  row.innerHTML = `<span>${name}</span>`;
  const t = document.createElement('div');
  t.dataset.target = key;
  t.style.cssText = 'width: 46px; height: 26px; border-radius: 13px; position: relative; cursor: pointer';
  const knob = document.createElement('div');
  knob.style.cssText = 'width: 22px; height: 22px; border-radius: 11px; background: #fff; position: absolute; top: 2px; box-shadow: 0 1px 2px #0004';
  t.appendChild(knob);
  const paint = () => { t.style.background = state[key] ? '#34a853' : '#c5cad3';
                        knob.style.left = state[key] ? '22px' : '2px'; };
  paint();
  t.addEventListener('click', () => { state[key] = !state[key]; paint(); report({...state}); });
  row.appendChild(t);
  list.appendChild(row);
}
report({...state});
""",
)

# --- L2: several steps -----------------------------------------------------

LOGIN = page(
    "login",
    "Sign in",
    """
<header>Acme Portal</header>
<main><div class="card" style="width: 380px">
 <label for="u">Username</label><input type="text" id="u" data-target="username" autocomplete="off">
 <label for="p">Password</label><input type="password" id="p" data-target="password" autocomplete="off">
 <div class="row" style="margin-top: 16px">
  <button class="primary" id="go" data-target="login">Sign in</button>
  <a href="#" class="muted" data-target="forgot">Forgot password?</a>
 </div>
 <div class="msg" id="msg"></div>
</div></main>""",
    """
const attempts = [];
const u = document.getElementById('u'), p = document.getElementById('p');
function submit() {
  attempts.push([u.value, p.value]);
  const ok = u.value === 'alice' && p.value === 'tulip42';
  document.getElementById('msg').textContent = ok ? 'Welcome, alice!' : 'Wrong username or password';
  report({attempts, ok, username: u.value});
}
document.getElementById('go').addEventListener('click', submit);
p.addEventListener('keydown', e => { if (e.key === 'Enter') submit(); });
[u, p].forEach(el => el.addEventListener('input', () => report({attempts, typing: [u.value, p.value.length]})));
report({attempts});
""",
)

DROPDOWN = page(
    "dropdown",
    "Profile",
    """
<header>Profile</header>
<main><div class="card" style="width: 420px">
 <label>Country</label>
 <div id="dd" data-target="dropdown" style="border: 1px solid #b8c0cc; border-radius: 6px; padding: 8px 10px; width: 280px; cursor: pointer; background: #fff">
   <span id="cur">United States</span> <span style="float: right">▾</span></div>
 <div id="opts" style="display: none; position: absolute; width: 280px; background: #fff; border: 1px solid #b8c0cc; border-radius: 6px; box-shadow: 0 6px 18px #0002; z-index: 5"></div>
 <div class="row" style="margin-top: 18px">
  <button class="primary" id="save" data-target="save">Save</button>
  <span class="msg" id="msg"></span>
 </div>
</div></main>""",
    """
const countries = ['Australia', 'Brazil', 'Canada', 'France', 'Germany', 'India', 'Italy',
  'Japan', 'Mexico', 'South Korea', 'Spain', 'United Kingdom', 'United States'];
let current = 'United States', saved = null;
const opts = document.getElementById('opts');
for (const c of countries) {
  const o = document.createElement('div');
  o.textContent = c; o.dataset.target = 'opt_' + c;
  o.style.cssText = 'padding: 5px 10px; cursor: pointer';
  o.onmouseenter = () => o.style.background = '#e8f0fe';
  o.onmouseleave = () => o.style.background = '';
  o.onclick = e => { current = c; document.getElementById('cur').textContent = c;
                     opts.style.display = 'none'; report({current, saved}); e.stopPropagation(); };
  opts.appendChild(o);
}
document.getElementById('dd').onclick = () => {
  opts.style.display = opts.style.display === 'none' ? 'block' : 'none'; layout(); };
document.getElementById('save').onclick = () => {
  saved = current; document.getElementById('msg').textContent = 'Saved: ' + saved; report({current, saved}); };
report({current, saved});
""",
)

SLIDER = page(
    "slider",
    "Sound",
    """
<header>Sound</header>
<main><div class="card" style="width: 520px">
 <label>Output volume: <span id="val">20</span></label>
 <div id="track" data-target="track" style="position: relative; height: 8px; width: 400px; margin: 22px 0; background: #c5cad3; border-radius: 4px; cursor: pointer">
  <div id="fill" style="height: 8px; background: #2f6fde; border-radius: 4px"></div>
  <div id="knob" data-target="knob" style="position: absolute; top: -8px; width: 24px; height: 24px; border-radius: 12px; background: #fff; border: 2px solid #2f6fde"></div>
 </div>
 <div class="row"><span class="muted">0</span><span style="flex: 1"></span><span class="muted">100</span></div>
 <div class="row" style="margin-top: 14px">
  <button class="primary" id="apply" data-target="apply">Apply</button>
  <span class="msg" id="msg"></span></div>
</div></main>""",
    """
let value = 20, applied = null, dragging = false;
const track = document.getElementById('track');
function paint() {
  document.getElementById('val').textContent = value;
  document.getElementById('fill').style.width = (value * 4) + 'px';
  document.getElementById('knob').style.left = (value * 4 - 12) + 'px';
}
function setFrom(e) {
  const r = track.getBoundingClientRect();
  value = Math.max(0, Math.min(100, Math.round((e.clientX - r.left) / r.width * 100)));
  paint(); report({value, applied});
}
track.addEventListener('mousedown', e => { dragging = true; setFrom(e); });
addEventListener('mousemove', e => { if (dragging) setFrom(e); });
addEventListener('mouseup', () => { if (dragging) { dragging = false; layout(); } });
document.getElementById('apply').onclick = () => {
  applied = value; document.getElementById('msg').textContent = 'Volume set to ' + value;
  report({value, applied}); };
paint(); report({value, applied});
""",
)

# --- L3: read, reason, then act --------------------------------------------

LAPTOPS = [
    ("Aero 14", 8, 899),
    ("Zenith Pro 16", 32, 2199),
    ("Swift Air 13", 16, 1149),
    ("Nimbus 15", 8, 749),
    ("Volt X 14", 16, 1029),
    ("Orbit 13", 16, 1299),
    ("Basalt 17", 64, 2899),
    ("Pico 12", 4, 499),
]

CHEAPEST = page(
    "cheapest",
    "Laptop store",
    """
<header>Laptop store</header>
<main>
 <div class="card"><table><thead><tr><th>Model</th><th>RAM</th><th>Price</th><th></th></tr></thead>
 <tbody id="tb"></tbody></table></div>
 <div class="card row"><span>Cart: <b id="cart">empty</b></span><span style="flex: 1"></span>
  <button id="clear" data-target="clear">Clear cart</button>
  <button class="primary" id="checkout" data-target="checkout">Checkout</button></div>
 <div class="msg" id="msg"></div>
</main>""",
    """
const laptops = %s;
const cart = []; let checkedOut = null;
const tb = document.getElementById('tb');
for (const [name, ram, price] of laptops) {
  const tr = document.createElement('tr');
  const key = name.toLowerCase().replace(/ /g, '_');
  tr.innerHTML = `<td>${name}</td><td>${ram} GB</td><td>$${price.toLocaleString()}</td>`;
  const td = document.createElement('td');
  const b = document.createElement('button'); b.textContent = 'Add to cart'; b.dataset.target = 'add_' + key;
  b.onclick = () => { cart.push(name); paint(); };
  td.appendChild(b); tr.appendChild(td); tb.appendChild(tr);
}
function paint() { document.getElementById('cart').textContent = cart.length ? cart.join(', ') : 'empty';
                   report({cart: [...cart], checkedOut}); }
document.getElementById('clear').onclick = () => { cart.length = 0; paint(); };
document.getElementById('checkout').onclick = () => { checkedOut = [...cart];
  document.getElementById('msg').textContent = 'Order placed: ' + (cart.join(', ') || 'nothing'); paint(); };
paint();
"""
    % json.dumps(LAPTOPS),
)

INVOICE_ITEMS = [("Paper reams", 12, 4.75), ("Toner cartridge", 3, 62.40),
                 ("Desk lamp", 2, 38.90), ("USB-C cable", 5, 9.99)]
INVOICE_TOTAL = round(sum(q * p for _, q, p in INVOICE_ITEMS), 2)

INVOICE = page(
    "invoice_total",
    "Invoice",
    """
<header>Invoice INV-2209</header>
<main>
 <div class="card"><table><thead><tr><th>Item</th><th>Qty</th><th>Unit price</th></tr></thead>
 <tbody id="tb"></tbody></table>
 <div class="muted" style="margin-top: 8px">Line totals are not shown. No tax applies.</div></div>
 <div class="card"><label for="t">Total (USD)</label>
  <div class="row"><input type="text" id="t" data-target="total" autocomplete="off" style="width: 160px">
  <button class="primary" id="go" data-target="submit">Submit</button></div>
  <div class="msg" id="msg"></div></div>
</main>""",
    """
const items = %s;
const tb = document.getElementById('tb');
for (const [name, qty, price] of items) {
  const tr = document.createElement('tr');
  tr.innerHTML = `<td>${name}</td><td>${qty}</td><td>$${price.toFixed(2)}</td>`; tb.appendChild(tr);
}
const submitted = [];
const t = document.getElementById('t');
function submit() { submitted.push(t.value); document.getElementById('msg').textContent = 'Submitted ' + t.value;
                    report({submitted: [...submitted]}); }
document.getElementById('go').onclick = submit;
t.addEventListener('keydown', e => { if (e.key === 'Enter') submit(); });
report({submitted});
"""
    % json.dumps(INVOICE_ITEMS),
)

EMAILS = [
    ("Priya Raman", "Offsite agenda", "Draft agenda for the June offsite"),
    ("Dana Whitfield", "Lunch on Friday?", "Thinking of the new ramen place"),
    ("Marcus Lee", "Q3 budget question", "Is travel in the Q3 budget?"),
    ("IT Support", "Password expiry", "Your password expires in 5 days"),
    ("Sofia Alvarez", "Design review notes", "Notes from Tuesday's review"),
    ("Newsletter", "This week in tech", "Ten stories you missed"),
    ("Tom Becker", "Invoice INV-2209", "Please approve the attached invoice"),
    ("Aisha Khan", "Hiring plan", "Updated headcount for H2"),
    ("Calendar", "Reminder: 1:1", "Your 1:1 with Sofia starts at 3pm"),
    ("Leo Martin", "Customer escalation", "Northwind needs a call today"),
    ("Dana Whitfield", "Q3 budget revision", "Revised Q3 numbers attached"),
    ("Grace Liu", "Team photo", "Photos from the summer party"),
    ("Facilities", "Office closure", "The office is closed on Monday"),
    ("Ben Ortiz", "Re: roadmap", "Agree with moving search to Q4"),
]

INBOX = page(
    "inbox_archive",
    "Inbox",
    """
<header>Mail · Inbox</header>
<main><div class="card" style="padding: 0" id="list"></div><div class="msg" id="msg"></div></main>""",
    """
const emails = %s;
const archived = [];
const list = document.getElementById('list');
emails.forEach(([from, subject, preview], i) => {
  const row = document.createElement('div');
  row.style.cssText = 'display: flex; align-items: center; gap: 12px; padding: 14px 18px; border-bottom: 1px solid #eee';
  row.innerHTML = `<div style="width: 150px; font-weight: 600">${from}</div>
    <div style="flex: 1"><div>${subject}</div><div class="muted">${preview}</div></div>`;
  const b = document.createElement('button'); b.textContent = 'Archive'; b.dataset.target = 'archive_' + i;
  b.onclick = () => { archived.push(i); row.remove(); report({archived: [...archived]}); layout(); };
  row.appendChild(b); list.appendChild(row);
});
addEventListener('scroll', () => { clearTimeout(window._t); window._t = setTimeout(layout, 200); });
report({archived});
"""
    % json.dumps(EMAILS),
)

PAGES = {
    "home": HOME,
    "click_submit": CLICK_SUBMIT,
    "toggle_setting": TOGGLE_SETTING,
    "login": LOGIN,
    "dropdown": DROPDOWN,
    "slider": SLIDER,
    "cheapest": CHEAPEST,
    "invoice_total": INVOICE,
    "inbox_archive": INBOX,
}
