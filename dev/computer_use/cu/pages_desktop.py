"""Larger sandbox web apps for desktop computer-use tasks.

Four ordinary-looking sites (a sign-up form, a shop, an encyclopedia and an
HR directory) built on the same page() helper as pages.py. Every page stays on
its /task/<id> pathname and moves between views with location.hash, and it
reports its full state to the harness on load and after every change. The data
constants below are exported so the checkers can compute expected answers.
"""

import json

from .pages import page  # page() already inlines pages.STYLE; EXTRA_CSS adds to it

__all__ = ["DESKTOP_PAGES", "HR_EMPLOYEES", "SHOP_PRODUCTS", "WIKI_FACTS"]


def _inject(script: str, **data) -> str:
    for key, value in data.items():
        script = script.replace(f"__{key}__", json.dumps(value))
    return script


# Shared extras on top of STYLE: taller targets and a few site-like widgets.
EXTRA_CSS = """
<style>
input[type=text], input[type=number], input[type=search], select {
  font: inherit; padding: 8px 10px; border: 1px solid #b8c0cc; border-radius: 6px;
  background: #fff; min-height: 38px; }
input[type=checkbox], input[type=radio] { width: 22px; height: 22px; margin: 0; cursor: pointer;
  vertical-align: middle; }
a { color: #2f6fde; }
.err { color: #b3261e; font-size: 13px; min-height: 18px; margin-top: 3px; }
.bad { border-color: #b3261e !important; background: #fff7f6 !important; }
.hidden { display: none !important; }
.linkbtn { background: none; border: none; color: #2f6fde; padding: 4px 2px; min-height: 28px; }
.linkbtn:hover { text-decoration: underline; }
.pill { display: inline-block; padding: 2px 9px; border-radius: 10px; font-size: 13px;
  background: #eef1f6; color: #45506a; }
button:disabled { opacity: .45; cursor: default; }
</style>
"""

# --- register ----------------------------------------------------------------

REGISTER_COUNTRIES = [
    "Australia", "Brazil", "Canada", "France", "Germany", "India", "Ireland", "Italy",
    "Japan", "Mexico", "Netherlands", "New Zealand", "Spain", "United Kingdom",
    "United States",
]

REGISTER = page(
    "register",
    "Create your account",
    EXTRA_CSS
    + """
<style>
.reg { width: 560px; margin: 8px auto; }
.reg input[type=text], .reg select { width: 100%; }
.reg label { margin: 12px 0 4px; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.agree { display: flex; align-items: center; gap: 10px; font-weight: 400; margin-top: 16px;
  min-height: 28px; cursor: pointer; }
.brand { font-weight: 700; letter-spacing: .3px; }
</style>
<header><span class="brand">Brightline</span> <span style="font-weight: 400; opacity: .8">· Account</span></header>
<main>
 <div class="card reg" id="formcard">
  <h2 style="margin: 0 0 4px">Create your account</h2>
  <div class="muted">It takes less than a minute. All fields are required.</div>
  <div id="summary" class="err" style="margin-top: 10px"></div>
  <label for="f_name">Full name</label>
  <input type="text" id="f_name" data-target="name" autocomplete="off">
  <div class="err" id="e_name"></div>
  <label for="f_email">Email</label>
  <input type="text" id="f_email" data-target="email" autocomplete="off">
  <div class="err" id="e_email"></div>
  <label for="f_phone">Phone</label>
  <input type="text" id="f_phone" data-target="phone" autocomplete="off">
  <div class="err" id="e_phone"></div>
  <label for="f_street">Street address</label>
  <input type="text" id="f_street" data-target="street" autocomplete="off">
  <div class="err" id="e_street"></div>
  <div class="two">
   <div><label for="f_city">City</label>
    <input type="text" id="f_city" data-target="city" autocomplete="off">
    <div class="err" id="e_city"></div></div>
   <div><label for="f_postal">Postal code</label>
    <input type="text" id="f_postal" data-target="postal" autocomplete="off">
    <div class="err" id="e_postal"></div></div>
  </div>
  <label for="f_country">Country</label>
  <select id="f_country" data-target="country" autocomplete="off"></select>
  <div class="err" id="e_country"></div>
  <label class="agree" for="f_agree"><input type="checkbox" id="f_agree" data-target="agree">
   I agree to the Terms of Service</label>
  <div class="err" id="e_agree"></div>
  <div class="row" style="margin-top: 14px">
   <button class="primary" id="create" data-target="create">Create account</button>
   <span class="muted">Already have an account? <a href="#signin" data-target="signin">Sign in</a></span>
  </div>
 </div>
 <div class="card reg hidden" id="done">
  <h2 style="margin: 0 0 6px">Welcome aboard!</h2>
  <div>Your account has been created. We sent a confirmation link to <b id="d_email"></b>.</div>
  <table style="margin-top: 14px"><tbody id="d_rows"></tbody></table>
 </div>
</main>""",
    _inject(
        r"""
const COUNTRIES = __COUNTRIES__;
const FIELDS = ['name', 'email', 'phone', 'street', 'city', 'postal', 'country'];
const LABELS = {name: 'Full name', email: 'Email', phone: 'Phone', street: 'Street address',
  city: 'City', postal: 'Postal code', country: 'Country'};
const sel = document.getElementById('f_country');
sel.innerHTML = '<option value="">Select a country…</option>' +
  COUNTRIES.map(c => `<option value="${c}">${c}</option>`).join('');
const agree = document.getElementById('f_agree');
let attempts = 0, submitted = null;
const el = k => document.getElementById('f_' + k);
const val = k => el(k).value.trim();
function draft() { const d = {}; FIELDS.forEach(k => d[k] = val(k)); d.agreed = agree.checked; return d; }
function state() {
  return submitted ? {submitted, agreed: true, attempts} : {submitted: null, attempts, draft: draft()};
}
function setErr(k, msg) {
  document.getElementById('e_' + k).textContent = msg || '';
  if (k !== 'agree') el(k).classList.toggle('bad', !!msg);
}
function submit() {
  attempts++;
  let bad = 0;
  for (const k of FIELDS) {
    let msg = '';
    if (!val(k)) msg = k === 'country' ? 'Please select a country.' : LABELS[k] + ' is required.';
    else if (k === 'email' && !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(val(k))) msg = 'Enter a valid email address.';
    setErr(k, msg); if (msg) bad++;
  }
  const agreeMsg = agree.checked ? '' : 'You must agree to the Terms of Service.';
  setErr('agree', agreeMsg); if (agreeMsg) bad++;
  document.getElementById('summary').textContent =
    bad ? `Please fix ${bad} problem${bad > 1 ? 's' : ''} below.` : '';
  if (!bad) {
    submitted = {}; FIELDS.forEach(k => submitted[k] = val(k));
    document.getElementById('formcard').classList.add('hidden');
    document.getElementById('done').classList.remove('hidden');
    document.getElementById('d_email').textContent = submitted.email;
    document.getElementById('d_rows').innerHTML = FIELDS.map(k => {
      const td = document.createElement('td'); td.textContent = submitted[k];
      return `<tr><th style="width: 160px">${LABELS[k]}</th>${td.outerHTML}</tr>`;
    }).join('');
  }
  report(state()); layout();
}
document.getElementById('create').addEventListener('click', submit);
FIELDS.forEach(k => {
  el(k).addEventListener('input', () => { setErr(k, ''); report(state()); });
  el(k).addEventListener('change', () => { setErr(k, ''); report(state()); });
  if (k !== 'country') el(k).addEventListener('keydown', e => { if (e.key === 'Enter') submit(); });
});
agree.addEventListener('change', () => { if (agree.checked) setErr('agree', ''); report(state()); });
report(state());
""",
        COUNTRIES=REGISTER_COUNTRIES,
    ),
)

# --- shop --------------------------------------------------------------------

SHOP_PRODUCTS = [
    # Office
    {"name": "Gel Pen 12-pack", "category": "Office", "price": 6.49, "rating": 4.4, "stock": 120,
     "description": "Smooth 0.7 mm black gel pens with a soft rubber grip."},
    {"name": "Gel Pen 24-pack", "category": "Office", "price": 11.99, "rating": 4.5, "stock": 85,
     "description": "The same 0.7 mm gel pens in a value box of 24, assorted colors."},
    {"name": "A5 Dotted Notebook", "category": "Office", "price": 8.50, "rating": 4.7, "stock": 64,
     "description": "160 pages of 100 gsm dotted paper with a lay-flat binding."},
    {"name": "Bamboo Desk Organizer", "category": "Office", "price": 24.00, "rating": 4.2,
     "stock": 31, "description": "Five compartments for pens, notes and a phone, in solid bamboo."},
    {"name": "Ergonomic Mesh Chair", "category": "Office", "price": 189.00, "rating": 4.3,
     "stock": 12, "description": "Breathable mesh back, adjustable lumbar support and 4D armrests."},
    {"name": "Heavy Duty Stapler", "category": "Office", "price": 17.25, "rating": 4.1, "stock": 40,
     "description": "Staples up to 100 sheets with a spring-assisted lever."},
    # Kitchen
    {"name": "Chef's Knife 8 in", "category": "Kitchen", "price": 54.00, "rating": 4.8, "stock": 22,
     "description": "Forged high-carbon steel blade with a full-tang walnut handle."},
    {"name": "Bamboo Cutting Board", "category": "Kitchen", "price": 29.50, "rating": 4.6,
     "stock": 48, "description": "Large two-sided board with a juice groove, 45 x 30 cm."},
    {"name": "Pour-Over Coffee Kettle", "category": "Kitchen", "price": 42.00, "rating": 4.5,
     "stock": 19, "description": "1 L stainless gooseneck kettle with a built-in thermometer."},
    {"name": "Glass Food Containers (set of 5)", "category": "Kitchen", "price": 34.99,
     "rating": 4.4, "stock": 37, "description": "Oven-safe borosilicate glass with snap-lock lids."},
    {"name": "Ceramic Mug 350 ml", "category": "Kitchen", "price": 12.00, "rating": 4.3, "stock": 90,
     "description": "Glazed stoneware mug in speckled white, dishwasher safe."},
    {"name": "Ceramic Mug 450 ml", "category": "Kitchen", "price": 13.50, "rating": 4.4, "stock": 72,
     "description": "The larger version of our speckled stoneware mug."},
    # Electronics
    {"name": "Wireless Mouse", "category": "Electronics", "price": 24.99, "rating": 4.2,
     "stock": 58, "description": "Quiet-click 2.4 GHz mouse with a 12-month battery life."},
    {"name": "Wireless Mouse Pro", "category": "Electronics", "price": 49.99, "rating": 4.6,
     "stock": 26, "description": "Rechargeable mouse with a precision scroll wheel and 3 profiles."},
    {"name": "USB-C Charger 30 W", "category": "Electronics", "price": 27.00, "rating": 4.5,
     "stock": 66, "description": "Compact GaN charger for phones and tablets."},
    {"name": "USB-C Charger 65 W", "category": "Electronics", "price": 44.00, "rating": 4.7,
     "stock": 33, "description": "Two-port GaN charger that can power a laptop."},
    {"name": "Noise-Cancelling Headphones", "category": "Electronics", "price": 159.00,
     "rating": 4.6, "stock": 14, "description": "Over-ear headphones with 30 hours of battery."},
    {"name": "Bluetooth Speaker Mini", "category": "Electronics", "price": 39.95, "rating": 4.1,
     "stock": 45, "description": "Palm-sized waterproof speaker with a carabiner loop."},
    # Outdoor
    {"name": "Steel Water Bottle 500 ml", "category": "Outdoor", "price": 18.00, "rating": 4.5,
     "stock": 80, "description": "Double-wall insulated bottle; keeps drinks cold for 24 hours."},
    {"name": "Steel Water Bottle 750 ml", "category": "Outdoor", "price": 22.00, "rating": 4.6,
     "stock": 54, "description": "The larger insulated bottle, with a wide mouth for ice."},
    {"name": "Trekking Poles (pair)", "category": "Outdoor", "price": 64.00, "rating": 4.4,
     "stock": 18, "description": "Collapsible aluminium poles with cork grips."},
    {"name": "LED Camping Lantern", "category": "Outdoor", "price": 31.50, "rating": 4.3,
     "stock": 29, "description": "400-lumen lantern with a USB-rechargeable battery."},
    {"name": "Two-Person Tent", "category": "Outdoor", "price": 149.00, "rating": 4.5, "stock": 9,
     "description": "Freestanding 3-season tent weighing 1.9 kg."},
    {"name": "Packable Rain Jacket", "category": "Outdoor", "price": 79.00, "rating": 4.2,
     "stock": 25, "description": "Waterproof shell that packs into its own pocket."},
]

SHOP = page(
    "shop",
    "Northwind Supply",
    EXTRA_CSS
    + """
<style>
header { display: flex; align-items: center; gap: 18px; }
header .logo { font-size: 19px; font-weight: 700; color: #fff; text-decoration: none; padding: 4px 0; }
header nav { flex: 1; display: flex; gap: 6px; }
header nav button, #cartbtn { background: transparent; color: #fff; border-color: #ffffff55; }
#badge { display: inline-block; min-width: 22px; padding: 0 6px; margin-left: 6px; border-radius: 11px;
  background: #f5b700; color: #23324a; font-weight: 700; font-size: 13px; line-height: 22px; text-align: center; }
.toolbar { display: flex; gap: 12px; align-items: center; margin-bottom: 16px; }
.toolbar input { width: 320px; }
.grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
.prod { background: #fff; border: 1px solid #d9dde5; border-radius: 10px; padding: 14px; display: flex;
  flex-direction: column; gap: 4px; }
.prod .thumb { height: 64px; border-radius: 8px; display: flex; align-items: center; justify-content: center;
  font-size: 26px; font-weight: 700; color: #fff; margin-bottom: 6px; }
.prod .name { text-align: left; font-weight: 600; color: #1d2330; padding: 4px 0; }
.price { font-weight: 700; }
.stars { color: #c98a00; }
.detail { display: grid; grid-template-columns: 260px 1fr; gap: 24px; }
.detail .thumb { height: 220px; font-size: 64px; }
.qty { width: 80px; }
.addr input[type=text] { width: 100%; }
.addr label { margin: 10px 0 4px; }
.ship { display: flex; align-items: center; gap: 10px; font-weight: 400; min-height: 30px; cursor: pointer; }
.crumb { margin-bottom: 12px; }
</style>
<header>
 <a class="logo" href="#/" data-target="logo">Northwind Supply</a>
 <nav><button id="nav_shop" data-target="nav_shop">Shop all</button></nav>
 <button id="cartbtn" data-target="cart">Cart<span id="badge">0</span></button>
</header>
<main id="view"></main>
<footer class="muted" style="padding: 0 24px 24px">Free returns within 30 days · Ships from Portland, OR</footer>""",
    _inject(
        r"""
const PRODUCTS = __PRODUCTS__;
const COLORS = {Office: '#5b6ee1', Kitchen: '#d9773a', Electronics: '#2b8a9e', Outdoor: '#3f8f4a'};
let cart = [];  // [{id, qty}]
let order = null, orderNo = 583100, lastView = 'catalog';
const ui = {q: '', cat: 'All', sort: 'featured'};
const draft = {name: '', street: '', city: '', postal: '', shipping: 'Standard'};
const view = document.getElementById('view');
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const money = n => '$' + n.toFixed(2);
const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
const initials = n => n.split(/\s+/).slice(0, 2).map(w => w[0]).join('').toUpperCase();
const stars = r => '★'.repeat(Math.round(r)) + '☆'.repeat(5 - Math.round(r));
const subtotal = () => cart.reduce((s, c) => s + PRODUCTS[c.id].price * c.qty, 0);
const SHIP = {Standard: 5, Express: 15};
function state() {
  return {view: lastView, cart: cart.map(c => ({name: PRODUCTS[c.id].name, qty: c.qty})), order};
}
function send() {
  const n = cart.reduce((s, c) => s + c.qty, 0);
  document.getElementById('badge').textContent = n;
  report(state());
}
function go(h) { if (location.hash === h) render(); else location.hash = h; }
document.getElementById('cartbtn').onclick = () => go('#/cart');
document.getElementById('nav_shop').onclick = () => go('#/');

function catalog() {
  lastView = 'catalog';
  const cats = ['All', 'Office', 'Kitchen', 'Electronics', 'Outdoor'];
  view.innerHTML = `
   <div class="toolbar">
    <input type="search" id="q" placeholder="Search products" data-target="search" autocomplete="off" value="${esc(ui.q)}">
    <button id="qgo" data-target="search_go">Search</button>
    <label class="muted" style="margin: 0; font-weight: 400" for="cat">Category</label>
    <select id="cat" data-target="category">${cats.map(c => `<option${c === ui.cat ? ' selected' : ''}>${c}</option>`).join('')}</select>
    <label class="muted" style="margin: 0; font-weight: 400" for="sort">Sort by</label>
    <select id="sort" data-target="sort">
     <option value="featured">Featured</option><option value="asc">Price: low to high</option>
     <option value="desc">Price: high to low</option></select>
    <span class="muted" id="count" style="margin-left: auto"></span>
   </div>
   <div class="grid" id="grid"></div>`;
  document.getElementById('sort').value = ui.sort;
  const q = document.getElementById('q');
  q.oninput = () => { ui.q = q.value; fill(); };
  q.onkeydown = e => { if (e.key === 'Enter') { ui.q = q.value; fill(); } };
  document.getElementById('qgo').onclick = () => { ui.q = q.value; fill(); };
  document.getElementById('cat').onchange = e => { ui.cat = e.target.value; fill(); };
  document.getElementById('sort').onchange = e => { ui.sort = e.target.value; fill(); };
  fill();
}
function fill() {
  const words = ui.q.toLowerCase().split(/\s+/).filter(Boolean);
  let ids = PRODUCTS.map((p, i) => i).filter(i => {
    const p = PRODUCTS[i];
    if (ui.cat !== 'All' && p.category !== ui.cat) return false;
    const hay = (p.name + ' ' + p.category + ' ' + p.description).toLowerCase();
    return words.every(w => hay.includes(w));
  });
  if (ui.sort === 'asc') ids.sort((a, b) => PRODUCTS[a].price - PRODUCTS[b].price);
  if (ui.sort === 'desc') ids.sort((a, b) => PRODUCTS[b].price - PRODUCTS[a].price);
  document.getElementById('count').textContent = ids.length + ' product' + (ids.length === 1 ? '' : 's');
  document.getElementById('grid').innerHTML = ids.length ? ids.map(i => {
    const p = PRODUCTS[i];
    return `<div class="prod">
      <div class="thumb" style="background: ${COLORS[p.category]}; cursor: pointer" data-id="${i}">${initials(p.name)}</div>
      <span class="pill" style="align-self: flex-start">${p.category}</span>
      <button class="linkbtn name" data-target="product_${slug(p.name)}" data-id="${i}">${esc(p.name)}</button>
      <div><span class="stars">${stars(p.rating)}</span> <span class="muted">${p.rating.toFixed(1)}</span></div>
      <div class="price">${money(p.price)}</div></div>`;
  }).join('') : '<div class="muted">No products match your search.</div>';
  document.querySelectorAll('#grid [data-id]').forEach(b => b.onclick = () => go('#/product/' + b.dataset.id));
  send(); layout();
}

function product(id) {
  const p = PRODUCTS[id];
  if (!p) return notFound();
  lastView = 'product';
  view.innerHTML = `
   <div class="crumb"><button class="linkbtn" id="back" data-target="back">← Back to products</button></div>
   <div class="card detail">
    <div class="prod" style="border: none; padding: 0"><div class="thumb" style="background: ${COLORS[p.category]}">${initials(p.name)}</div></div>
    <div>
     <span class="pill">${p.category}</span>
     <h2 style="margin: 8px 0 4px" id="pname">${esc(p.name)}</h2>
     <div><span class="stars">${stars(p.rating)}</span> <span class="muted">${p.rating.toFixed(1)} out of 5</span></div>
     <div class="price" style="font-size: 22px; margin: 10px 0">${money(p.price)}</div>
     <p>${esc(p.description)}</p>
     <div class="muted" style="margin-bottom: 12px">${p.stock} in stock</div>
     <div class="row">
      <label for="qty" style="margin: 0">Quantity</label>
      <input type="number" class="qty" id="qty" min="1" max="${p.stock}" value="1" data-target="qty" autocomplete="off">
      <button class="primary" id="add" data-target="add_to_cart">Add to cart</button>
     </div>
     <div class="msg" id="msg"></div>
    </div>
   </div>`;
  document.getElementById('back').onclick = () => go('#/');
  document.getElementById('add').onclick = () => {
    let q = parseInt(document.getElementById('qty').value, 10);
    if (!(q >= 1)) q = 1;
    const line = cart.find(c => c.id === id);
    if (line) line.qty = Math.min(p.stock, line.qty + q); else cart.push({id, qty: Math.min(p.stock, q)});
    document.getElementById('msg').innerHTML =
      `Added ${q} × ${esc(p.name)} to your cart. <button class="linkbtn" id="tocart" data-target="view_cart">View cart</button>`;
    document.getElementById('tocart').onclick = () => go('#/cart');
    send(); layout();
  };
  send(); layout();
}

function cartView() {
  lastView = 'cart';
  if (!cart.length) {
    view.innerHTML = `<div class="card"><h2 style="margin-top: 0">Your cart</h2>
      <p class="muted">Your cart is empty.</p><button id="shop" data-target="continue">Continue shopping</button></div>`;
    document.getElementById('shop').onclick = () => go('#/');
    send(); layout(); return;
  }
  view.innerHTML = `<div class="card"><h2 style="margin-top: 0">Your cart</h2>
    <table><thead><tr><th>Product</th><th>Price</th><th>Quantity</th><th>Total</th><th></th></tr></thead>
    <tbody>${cart.map((c, i) => {
      const p = PRODUCTS[c.id], s = slug(p.name);
      return `<tr><td>${esc(p.name)}</td><td>${money(p.price)}</td>
       <td><input type="number" class="qty" min="1" max="${p.stock}" value="${c.qty}" data-i="${i}" data-target="cart_qty_${s}" autocomplete="off"></td>
       <td>${money(p.price * c.qty)}</td>
       <td><button class="danger" data-rm="${i}" data-target="remove_${s}">Remove</button></td></tr>`;
    }).join('')}</tbody></table>
    <div class="row" style="justify-content: flex-end; margin-top: 16px; gap: 20px">
     <span>Subtotal: <b id="subtotal">${money(subtotal())}</b></span>
     <button id="more" data-target="continue">Continue shopping</button>
     <button class="primary" id="checkout" data-target="checkout">Proceed to checkout</button>
    </div></div>`;
  view.querySelectorAll('[data-i]').forEach(inp => inp.onchange = () => {
    const c = cart[+inp.dataset.i];
    let q = parseInt(inp.value, 10);
    if (!(q >= 1)) q = 1;
    c.qty = Math.min(PRODUCTS[c.id].stock, q);
    cartView();
  });
  view.querySelectorAll('[data-rm]').forEach(b => b.onclick = () => { cart.splice(+b.dataset.rm, 1); cartView(); });
  document.getElementById('more').onclick = () => go('#/');
  document.getElementById('checkout').onclick = () => go('#/checkout');
  send(); layout();
}

function checkout() {
  if (!cart.length) return go('#/cart');
  lastView = 'checkout';
  const sub = subtotal();
  view.innerHTML = `<div class="detail" style="grid-template-columns: 1fr 320px">
   <div class="card addr"><h2 style="margin-top: 0">Shipping address</h2>
    <label for="c_name">Full name</label><input type="text" id="c_name" data-target="ship_name" autocomplete="off">
    <div class="err" id="e_name"></div>
    <label for="c_street">Street address</label><input type="text" id="c_street" data-target="ship_street" autocomplete="off">
    <div class="err" id="e_street"></div>
    <div class="detail" style="grid-template-columns: 1fr 1fr; gap: 14px">
     <div><label for="c_city">City</label><input type="text" id="c_city" data-target="ship_city" autocomplete="off">
      <div class="err" id="e_city"></div></div>
     <div><label for="c_postal">Postal code</label><input type="text" id="c_postal" data-target="ship_postal" autocomplete="off">
      <div class="err" id="e_postal"></div></div>
    </div>
    <h3>Shipping method</h3>
    <label class="ship"><input type="radio" name="ship" value="Standard" data-target="ship_standard"> Standard (5–7 business days) · $5.00</label>
    <label class="ship"><input type="radio" name="ship" value="Express" data-target="ship_express"> Express (1–2 business days) · $15.00</label>
   </div>
   <div class="card"><h3 style="margin-top: 0">Order summary</h3>
    ${cart.map(c => `<div class="row" style="justify-content: space-between; margin: 6px 0">
      <span>${esc(PRODUCTS[c.id].name)} × ${c.qty}</span><span>${money(PRODUCTS[c.id].price * c.qty)}</span></div>`).join('')}
    <hr style="border: none; border-top: 1px solid #e5e8ee">
    <div class="row" style="justify-content: space-between"><span>Subtotal</span><span>${money(sub)}</span></div>
    <div class="row" style="justify-content: space-between; margin-top: 6px"><span>Shipping</span><span id="shipcost"></span></div>
    <div class="row" style="justify-content: space-between; margin-top: 10px; font-weight: 700"><span>Total</span><span id="total"></span></div>
    <button class="primary" id="place" data-target="place_order" style="width: 100%; margin-top: 16px">Place order</button>
    <button class="linkbtn" id="backcart" data-target="back_to_cart" style="margin-top: 8px">← Back to cart</button>
   </div></div>`;
  const keys = ['name', 'street', 'city', 'postal'];
  keys.forEach(k => {
    const inp = document.getElementById('c_' + k);
    inp.value = draft[k];
    inp.oninput = () => { draft[k] = inp.value; document.getElementById('e_' + k).textContent = '';
                          inp.classList.remove('bad'); send(); };
  });
  const totals = () => {
    document.getElementById('shipcost').textContent = money(SHIP[draft.shipping]);
    document.getElementById('total').textContent = money(sub + SHIP[draft.shipping]);
  };
  view.querySelectorAll('input[name=ship]').forEach(r => {
    r.checked = r.value === draft.shipping;
    r.onchange = () => { draft.shipping = r.value; totals(); send(); };
  });
  totals();
  document.getElementById('backcart').onclick = () => go('#/cart');
  document.getElementById('place').onclick = () => {
    let bad = false;
    keys.forEach(k => {
      const empty = !draft[k].trim();
      document.getElementById('e_' + k).textContent = empty ? 'Required' : '';
      document.getElementById('c_' + k).classList.toggle('bad', empty);
      bad = bad || empty;
    });
    if (bad) { send(); layout(); return; }
    orderNo += 1;
    order = {items: cart.map(c => ({name: PRODUCTS[c.id].name, qty: c.qty})),
      name: draft.name.trim(), street: draft.street.trim(), city: draft.city.trim(),
      postal: draft.postal.trim(), shipping: draft.shipping,
      total: Math.round((sub + SHIP[draft.shipping]) * 100) / 100};
    cart = [];
    go('#/confirmation');
  };
  send(); layout();
}

function confirmation() {
  if (!order) return go('#/');
  lastView = 'confirmation';
  view.innerHTML = `<div class="card" style="max-width: 620px">
   <h2 style="margin-top: 0">Thank you for your order!</h2>
   <p>Your order number is <b id="orderno" data-target="order_number">NW-${orderNo}</b>.</p>
   <p>We will ship ${order.items.map(i => esc(i.name) + ' × ' + i.qty).join(', ')} to
     ${esc(order.name)}, ${esc(order.street)}, ${esc(order.city)} ${esc(order.postal)} by ${order.shipping} shipping.</p>
   <p>Order total: <b>${money(order.total)}</b></p>
   <button id="again" data-target="continue">Continue shopping</button></div>`;
  document.getElementById('again').onclick = () => go('#/');
  send(); layout();
}

function notFound() {
  lastView = 'not_found';
  view.innerHTML = `<div class="card">Page not found. <button class="linkbtn" id="home" data-target="home">Go to the shop</button></div>`;
  document.getElementById('home').onclick = () => go('#/');
  send(); layout();
}

function render() {
  const h = location.hash.replace(/^#\/?/, '');
  const parts = h.split('/');
  if (h === '') catalog();
  else if (parts[0] === 'product') product(+parts[1]);
  else if (h === 'cart') cartView();
  else if (h === 'checkout') checkout();
  else if (h === 'confirmation') confirmation();
  else notFound();
  scrollTo(0, 0);
}
addEventListener('hashchange', render);
render();
""",
        PRODUCTS=SHOP_PRODUCTS,
    ),
)

# --- wiki --------------------------------------------------------------------

_K = "Area km²"


def _box(country, population, area, founded, elevation):
    return {"Country": country, "Population": population, _K: area, "Founded": founded,
            "Elevation m": elevation}


# title -> (infobox, one-line snippet, two paragraphs with [[links]])
WIKI_ARTICLES = {
    "Varenholm": (
        _box("Nordvala", 412870, 186.4, 1214, 38),
        "Varenholm is the second-largest city in Nordvala and the seat of Varenholm County.",
        [
            "Varenholm is the second-largest city in Nordvala and the administrative seat of "
            "[[Varenholm County]]. It lies on both banks of the [[Varenholm (river)|Varenholm "
            "river]] about 40 km upstream of its mouth at [[Saltreach]]. The city received its "
            "charter in 1214 and grew rich on the timber and salt trade.",
            "Today the city is known for its shipyards, its university and the copper-roofed "
            "Halvard Cathedral. Fast trains link Varenholm with the capital [[Lunevik]] in under "
            "two hours, and a regional line runs north to [[Eskerlund]].",
        ],
    ),
    "Varenholm (river)": (
        _box("Nordvala", None, 9420, None, 1180),
        "The Varenholm is a 312 km river in northern Nordvala that flows into the Gull Sound.",
        [
            "The Varenholm is a 312 km river in northern Nordvala. It rises at 1,180 m on the "
            "Skarn plateau near [[Eskerlund]] and drains a basin of 9,420 km² before reaching the "
            "Gull Sound at [[Saltreach]]. The area in the infobox is that of the drainage basin.",
            "The lower course passes through the city of [[Varenholm]], which takes its name from "
            "the river, and most of the basin lies within [[Varenholm County]]. Log driving on the "
            "river ended in 1961; it is now popular with canoeists and salmon anglers.",
        ],
    ),
    "Varenholm County": (
        _box("Nordvala", 1208455, 7835, 1688, 142),
        "Varenholm County is a county in northern Nordvala, with its seat at the city of Varenholm.",
        [
            "Varenholm County is one of the nine counties of Nordvala. It was formed in 1688 when "
            "the old Skarn province was divided, and it covers 7,835 km² of forest, lakes and "
            "farmland along the [[Varenholm (river)|Varenholm river]].",
            "The county seat is the city of [[Varenholm]], and other municipalities include the "
            "port of [[Saltreach]] and the mountain town of [[Eskerlund]]. With 1,208,455 "
            "inhabitants it is the most populous county outside the capital region around "
            "[[Lunevik]].",
        ],
    ),
    "Lunevik": (
        _box("Nordvala", 1873200, 412.7, 1047, 21),
        "Lunevik is the capital and largest city of Nordvala.",
        [
            "Lunevik is the capital and largest city of Nordvala, built on fourteen islands where "
            "Lake Orsa drains into the sea. It was founded as a fishing settlement in 1047 and "
            "became the royal seat in the fourteenth century.",
            "The city is the country's political and financial centre. Its old town and the "
            "Weighhouse Quarter are major tourist attractions, and ferries sail daily to "
            "[[Quellport]] in Estmark. Rail lines lead north to [[Varenholm]].",
        ],
    ),
    "Saltreach": (
        _box("Nordvala", 58340, 64.2, 1391, 6),
        "Saltreach is a port town at the mouth of the Varenholm river in Nordvala.",
        [
            "Saltreach is a port town in [[Varenholm County]], Nordvala, at the mouth of the "
            "[[Varenholm (river)|Varenholm river]]. Salt pans were worked here from the 1300s and "
            "the town was granted market rights in 1391.",
            "The deep-water harbour serves as the outport of [[Varenholm]]. The town's lighthouse, "
            "rebuilt in 1874, is one of the tallest on the Gull Sound.",
        ],
    ),
    "Eskerlund": (
        _box("Nordvala", 23915, 41.8, 1562, 611),
        "Eskerlund is a mountain town on the Skarn plateau in Nordvala.",
        [
            "Eskerlund is a small town on the Skarn plateau, close to the source of the "
            "[[Varenholm (river)|Varenholm river]]. It was founded in 1562 as a silver-mining "
            "camp and still keeps its wooden miners' cottages.",
            "In winter Eskerlund is a ski resort with 40 km of prepared trails. A regional railway "
            "connects it with [[Varenholm]], three hours to the south.",
        ],
    ),
    "Kestrava": (
        _box("Caldoria", 2304110, 529.3, 872, 214),
        "Kestrava is the capital of Caldoria and its largest city.",
        [
            "Kestrava is the capital of Caldoria. Founded in 872 at a ford of the Meline river, it "
            "is one of the oldest cities in the region and has 2,304,110 inhabitants.",
            "The city is home to the Caldorian parliament and the Old Basilica. The coastal city "
            "of [[Ondrelle]] lies 90 km to the west, and the road to the mountain town of "
            "[[Brisandor]] climbs through the Hollen Pass.",
        ],
    ),
    "Ondrelle": (
        _box("Caldoria", 187450, 98.6, 1320, 47),
        "Ondrelle is a coastal city in western Caldoria known for its glassworks.",
        [
            "Ondrelle is a coastal city in western Caldoria. It was founded in 1320 by glassmakers "
            "from the interior, and its harbour still exports glass and ceramics.",
            "The city is linked to [[Kestrava]] by motorway and to the hill town of "
            "[[Pellavine]] by a narrow-gauge railway built in 1903.",
        ],
    ),
    "Brisandor": (
        _box("Caldoria", 96720, 73.1, 1155, 1342),
        "Brisandor is a high mountain town in the Caldorian Alps.",
        [
            "Brisandor is a town in the Caldorian Alps, at 1,342 m one of the highest towns in "
            "the country. It grew up around a monastery founded in 1155.",
            "The town is a centre for climbing and cheese making. Buses run several times a day "
            "down to [[Kestrava]].",
        ],
    ),
    "Pellavine": (
        _box("Caldoria", 34108, 22.9, 1609, 288),
        "Pellavine is a hill town in Caldoria famous for its vineyards.",
        [
            "Pellavine is a hill town above the Meline valley in Caldoria. It was laid out in 1609 "
            "on a grid plan that survives almost unchanged.",
            "The surrounding vineyards produce the white Pellavine wine. The town is reached by "
            "the narrow-gauge railway from [[Ondrelle]].",
        ],
    ),
    "Quellport": (
        _box("Estmark", 641305, 233.8, 1502, 12),
        "Quellport is the main seaport of Estmark.",
        [
            "Quellport is the largest seaport of Estmark, founded in 1502 on a sheltered bay. Its "
            "container terminal is the busiest in the region.",
            "Ferries connect Quellport with [[Lunevik]] in Nordvala. Inland, the canal town of "
            "[[Tallowmere]] and the marshes of [[Dorrowfen]] are popular day trips.",
        ],
    ),
    "Tallowmere": (
        _box("Estmark", 77890, 51.4, 1733, 95),
        "Tallowmere is a canal town in Estmark known for its candle makers.",
        [
            "Tallowmere is a market town in Estmark, founded in 1733 where two canals meet. It "
            "takes its name from the tallow-candle trade that made it prosperous.",
            "The town lies an hour by barge from [[Quellport]] and borders the wetlands of "
            "[[Dorrowfen]].",
        ],
    ),
    "Dorrowfen": (
        _box("Estmark", 12460, 88.0, 1811, 3),
        "Dorrowfen is a village and nature reserve in the Estmark fens.",
        [
            "Dorrowfen is a village in the low fens of Estmark, only 3 m above sea level. It was "
            "settled in 1811 when the marsh was partly drained.",
            "Most of its 88 km² is now a bird reserve. The nearest towns are [[Tallowmere]] and "
            "[[Quellport]].",
        ],
    ),
    "Ashkarra": (
        _box("Ilvaria", 1029870, 318.5, 640, 905),
        "Ashkarra is the capital of Ilvaria, on a high plateau.",
        [
            "Ashkarra is the capital of Ilvaria and stands on a plateau at 905 m. It was founded "
            "in 640 as a caravan stop and is among the oldest continuously inhabited cities in "
            "the region.",
            "The city's covered bazaar is one of the largest in the world. Roads lead south to "
            "[[Tor Amsel]] and up into the mountains to [[Mirsk Hollow]].",
        ],
    ),
    "Mirsk Hollow": (
        _box("Ilvaria", 8215, 17.6, 1874, 1610),
        "Mirsk Hollow is a mountain village in Ilvaria built around hot springs.",
        [
            "Mirsk Hollow is a village in a high valley of Ilvaria, at 1,610 m. It was founded in "
            "1874 as a spa around its hot springs.",
            "The village is reached by a single mountain road from [[Ashkarra]].",
        ],
    ),
    "Tor Amsel": (
        _box("Ilvaria", 145300, 121.9, 1268, 432),
        "Tor Amsel is a fortified city in southern Ilvaria.",
        [
            "Tor Amsel is a city in southern Ilvaria, known for its ring of medieval walls begun "
            "in 1268. The walls are 4.2 km long and almost entirely intact.",
            "It is the second city of Ilvaria and a road and rail junction on the route to "
            "[[Ashkarra]].",
        ],
    ),
}

WIKI_FACTS = {title: dict(box) for title, (box, _, _) in WIKI_ARTICLES.items()}

WIKI = page(
    "wiki",
    "OpenAtlas",
    EXTRA_CSS
    + """
<style>
body { background: #f8f9fa; }
header { display: flex; align-items: center; gap: 20px; background: #fff; color: #202122;
  border-bottom: 1px solid #c8ccd1; }
header .logo { font-family: Georgia, serif; font-size: 22px; font-weight: 400; color: #202122;
  text-decoration: none; padding: 4px 0; }
header .logo b { font-weight: 700; }
#q { width: 380px; font-size: 15px; font-weight: 400; }
header button { font-size: 15px; font-weight: 400; }
.wrap { display: grid; grid-template-columns: 180px 1fr; gap: 20px; }
.side a { display: block; padding: 4px 0; font-size: 14px; min-height: 26px; }
.article { background: #fff; border: 1px solid #c8ccd1; padding: 18px 26px 26px; min-height: 420px; }
.article h1 { font-family: Georgia, serif; font-weight: 400; font-size: 28px; margin: 0 0 4px;
  border-bottom: 1px solid #c8ccd1; padding-bottom: 6px; }
.article p { line-height: 1.75; }
.article p a, .article li a, .results a { display: inline-block; padding: 2px 0; min-height: 24px; }
.infobox { float: right; width: 280px; margin: 0 0 14px 20px; border: 1px solid #a2a9b1;
  background: #f8f9fa; font-size: 14px; }
.infobox caption { font-weight: 700; padding: 8px; background: #dce6f2; }
.infobox th, .infobox td { padding: 6px 8px; border-bottom: 1px solid #e3e6ea; }
.results li { margin: 10px 0; }
.results .snip { color: #54595d; font-size: 14px; }
</style>
<header>
 <a class="logo" href="#/" data-target="logo"><b>Open</b>Atlas</a>
 <input type="search" id="q" placeholder="Search OpenAtlas" data-target="search" autocomplete="off">
 <button id="go" data-target="search_go">Search</button>
</header>
<main class="wrap">
 <div class="side">
  <a href="#/" data-target="side_main">Main page</a>
  <a href="#/random" data-target="side_random">Random article</a>
  <a href="#/about" data-target="side_about">About OpenAtlas</a>
 </div>
 <div class="article" id="view"></div>
</main>""",
    _inject(
        r"""
const ARTICLES = __ARTICLES__;
const TITLES = Object.keys(ARTICLES);
const visited = [];
let current = null;
const view = document.getElementById('view');
const q = document.getElementById('q');
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const href = t => '#/wiki/' + encodeURIComponent(t);
const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
const fmt = v => v === null ? '—' : (typeof v === 'number' ? v.toLocaleString('en-US') : esc(v));
function links(text) {
  return esc(text).replace(/\[\[([^\]|]+)(?:\|([^\]]+))?\]\]/g, (m, t, label) =>
    `<a href="${href(t)}" data-target="link_${slug(t)}">${label || t}</a>`);
}
function send() { report({article: current, history: [...visited]}); layout(); }

function mainPage() {
  current = null;
  view.innerHTML = `<h1>Welcome to OpenAtlas</h1>
   <p>OpenAtlas is a free encyclopedia of places that anyone can edit. It has ${TITLES.length} articles.</p>
   <h3>Featured article</h3>
   <p><b><a href="${href('Tor Amsel')}" data-target="featured">Tor Amsel</a></b> — ${links(ARTICLES['Tor Amsel'][1])}
     Its medieval walls are 4.2 km long and almost entirely intact.</p>
   <h3>Did you know…</h3>
   <ul>
    <li>…that <a href="${href('Dorrowfen')}">Dorrowfen</a> lies only 3 m above sea level?</li>
    <li>…that the old town of <a href="${href('Lunevik')}">Lunevik</a> is spread across fourteen islands?</li>
    <li>…that <a href="${href('Pellavine')}">Pellavine</a> still follows its 1609 grid plan?</li>
   </ul>`;
  send();
}
function article(title) {
  const a = ARTICLES[title];
  if (!a) {
    current = null;
    view.innerHTML = `<h1>${esc(title)}</h1><p>OpenAtlas does not have an article with this exact name.
      <a href="#/search/${encodeURIComponent(title)}" data-target="search_for">Search for "${esc(title)}"</a>.</p>`;
    return send();
  }
  const [box, , paras] = a;
  current = title;
  visited.push(title);
  const rows = Object.entries(box).map(([k, v]) => `<tr><th>${esc(k)}</th><td>${k === 'Founded' && v !== null ? v : fmt(v)}</td></tr>`).join('');
  view.innerHTML = `<h1 id="title">${esc(title)}</h1>
   <div class="muted" style="font-size: 13px; margin-bottom: 12px">From OpenAtlas, the free encyclopedia of places</div>
   <table class="infobox"><caption>${esc(title)}</caption><tbody>${rows}</tbody></table>
   ${paras.map(p => `<p>${links(p)}</p>`).join('')}
   <div style="clear: both"></div>`;
  send();
}
function search(term) {
  current = null;
  q.value = term;
  const t = term.trim().toLowerCase();
  let hits = t ? TITLES.filter(x => x.toLowerCase().includes(t)) : [];
  if (t && !hits.length) hits = TITLES.filter(x => ARTICLES[x][2].join(' ').toLowerCase().includes(t));
  view.innerHTML = `<h1>Search results</h1>
   <p class="muted">${hits.length} result${hits.length === 1 ? '' : 's'} for “${esc(term)}”</p>
   <ul class="results">${hits.map(x => `<li><a href="${href(x)}" data-target="result_${slug(x)}">${esc(x)}</a>
     <div class="snip">${esc(ARTICLES[x][1])}</div></li>`).join('') ||
     '<li>There were no results matching the query.</li>'}</ul>`;
  send();
}
function about() {
  current = null;
  view.innerHTML = `<h1>About OpenAtlas</h1><p>OpenAtlas collects articles about towns, rivers and regions.
    Every article has an infobox with the place's country, population, area, founding year and elevation.</p>`;
  send();
}
function render() {
  const h = decodeURIComponent(location.hash.replace(/^#\/?/, ''));
  if (h.startsWith('wiki/')) article(h.slice(5));
  else if (h.startsWith('search/')) search(h.slice(7));
  else if (h === 'about') about();
  else if (h === 'random') { location.replace(href(TITLES[Math.floor(Math.random() * TITLES.length)])); return; }
  else mainPage();
  scrollTo(0, 0);
}
function doSearch() {
  const h = '#/search/' + encodeURIComponent(q.value);
  if (location.hash === h) render(); else location.hash = h;
}
document.getElementById('go').onclick = doSearch;
q.addEventListener('keydown', e => { if (e.key === 'Enter') doSearch(); });
addEventListener('hashchange', render);
render();
""",
        ARTICLES=WIKI_ARTICLES,
    ),
)

# --- hr ----------------------------------------------------------------------

_HR_ROWS = [
    ("Amelia Hart", "Design", "Senior Product Designer", 118000, "2019-04-15"),
    ("Jonas Lindqvist", "Engineering", "Software Engineer II", 134000, "2020-09-01"),
    ("Priscilla Nwosu", "Finance", "Financial Analyst", 92000, "2021-02-08"),
    ("Marco Bellini", "Sales", "Account Executive", 98500, "2022-06-20"),
    ("Renata Oyelaran", "Sales", "VP of Sales", 184000, "2016-11-07"),
    ("Daniel Cho", "Engineering", "Staff Engineer", 158000, "2017-03-27"),
    ("Hannah Brooks", "Design", "UX Researcher", 104000, "2021-08-16"),
    ("Felix Ramirez", "Finance", "Controller", 141000, "2015-05-11"),
    ("Ines Duarte", "Engineering", "Engineering Manager", 162500, "2018-01-22"),
    ("Owen Gallagher", "Sales", "Sales Development Rep", 64000, "2023-03-06"),
    ("Mei Tanaka", "Engineering", "Software Engineer I", 112000, "2023-07-10"),
    ("Lucas Ferreira", "Design", "Visual Designer", 89000, "2022-01-31"),
    ("Sophie Laurent", "Finance", "Accountant", 78500, "2020-04-13"),
    ("Ravi Subramanian", "Sales", "Regional Sales Manager", 132000, "2018-09-24"),
    ("Grace Okafor", "Engineering", "Site Reliability Engineer", 146000, "2019-10-07"),
    ("Nathan Pierce", "Design", "Design Manager", 137000, "2017-08-14"),
    ("Elena Petrova", "Finance", "Payroll Specialist", 71000, "2021-11-29"),
    ("Tomasz Wierzbicki", "Engineering", "Principal Engineer", 176500, "2014-06-02"),
    ("Chloe Martin", "Sales", "Account Executive", 101000, "2021-05-17"),
    ("Samuel Adeyemi", "Engineering", "Software Engineer II", 129500, "2020-12-07"),
    ("Isabel Moreno", "Design", "Product Designer", 98000, "2022-10-03"),
    ("Kenji Watanabe", "Finance", "FP&A Manager", 126000, "2019-02-18"),
    ("Laura Becker", "Engineering", "QA Engineer", 97000, "2022-04-25"),
    ("Victor Huang", "Sales", "Account Manager", 88000, "2023-01-09"),
    ("Nadia Rahman", "Engineering", "Data Engineer", 141500, "2021-06-14"),
    ("Patrick O'Neill", "Finance", "Finance Director", 168000, "2016-03-21"),
    ("Zoe Kowalski", "Design", "Junior Designer", 67000, "2024-02-12"),
    ("Ahmed Haddad", "Engineering", "Frontend Engineer", 123000, "2022-08-29"),
    ("Julia Svensson", "Sales", "Sales Operations Analyst", 76000, "2023-09-18"),
    ("Bruno Costa", "Engineering", "Backend Engineer", 138000, "2020-03-02"),
]

HR_EMPLOYEES = [
    {"name": n, "department": d, "title": t, "salary": s, "start_date": sd}
    for n, d, t, s, sd in _HR_ROWS
]

HR = page(
    "hr",
    "People directory",
    EXTRA_CSS
    + """
<style>
header { display: flex; align-items: center; gap: 16px; }
header .sub { font-weight: 400; opacity: .75; font-size: 15px; }
.bar { display: flex; align-items: center; gap: 12px; margin-bottom: 14px; }
th .sortbtn { background: none; border: none; padding: 4px 0; font-weight: 700; color: #1d2330;
  min-height: 28px; }
th .sortbtn:hover { color: #2f6fde; }
td.num, th.num { text-align: right; }
.promoted, .promoted:disabled { background: #e7f5ea; color: #1e7b34; border-color: #9fd3ab;
  opacity: 1; }
table { table-layout: fixed; }
.pager { display: flex; align-items: center; gap: 6px; margin-top: 14px; }
.pager button.cur { background: #23324a; color: #fff; border-color: #23324a; }
.pager button { min-width: 40px; }
</style>
<header>Acme Corp <span class="sub">· People directory</span></header>
<main><div class="card">
 <div class="bar">
  <h2 style="margin: 0; flex: 1">Employees</h2>
  <label for="dept" style="margin: 0">Department</label>
  <select id="dept" data-target="dept_filter">
   <option>All</option><option>Engineering</option><option>Sales</option><option>Design</option><option>Finance</option>
  </select>
 </div>
 <table><thead><tr>
  <th style="width: 19%"><button class="sortbtn" id="s_name" data-target="sort_name">Name</button></th>
  <th style="width: 15%">Department</th><th style="width: 24%">Title</th>
  <th class="num" style="width: 12%"><button class="sortbtn" id="s_salary" data-target="sort_salary">Salary</button></th>
  <th style="width: 15%; padding-left: 28px">Start date</th><th style="width: 15%"></th>
 </tr></thead><tbody id="tb"></tbody></table>
 <div class="pager" id="pager"></div>
</div></main>""",
    _inject(
        r"""
const EMP = __EMP__;
const PER = 10;
let pageNo = 1, filter = 'All', sortKey = null, sortDir = 'asc';
const promoted = [];
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const date = s => { const [y, m, d] = s.split('-').map(Number); return `${MONTHS[m - 1]} ${d}, ${y}`; };
const sortName = () => sortKey ? sortKey + '_' + sortDir : null;
function rows() {
  let r = EMP.filter(e => filter === 'All' || e.department === filter);
  if (sortKey === 'salary') r = [...r].sort((a, b) => a.salary - b.salary);
  if (sortKey === 'name') r = [...r].sort((a, b) => a.name.localeCompare(b.name));
  if (sortKey && sortDir === 'desc') r.reverse();
  return r;
}
function render() {
  const all = rows();
  const pages = Math.max(1, Math.ceil(all.length / PER));
  pageNo = Math.min(Math.max(1, pageNo), pages);
  const shown = all.slice((pageNo - 1) * PER, pageNo * PER);
  document.getElementById('tb').innerHTML = shown.map(e => {
    const done = promoted.includes(e.name);
    return `<tr><td>${esc(e.name)}</td><td>${e.department}</td><td>${esc(e.title)}</td>
      <td class="num">$${e.salary.toLocaleString('en-US')}</td><td style="padding-left: 28px">${date(e.start_date)}</td>
      <td><button class="${done ? 'promoted' : ''}" data-name="${esc(e.name)}" data-target="promote_${slug(e.name)}"
        ${done ? 'disabled' : ''}>${done ? 'Promoted ✓' : 'Promote'}</button></td></tr>`;
  }).join('');
  document.querySelectorAll('#tb button[data-name]').forEach(b => b.onclick = () => {
    if (!promoted.includes(b.dataset.name)) promoted.push(b.dataset.name);
    render();
  });
  const arrow = k => sortKey === k ? (sortDir === 'asc' ? ' ▲' : ' ▼') : ' ↕';
  document.getElementById('s_name').textContent = 'Name' + arrow('name');
  document.getElementById('s_salary').textContent = 'Salary' + arrow('salary');
  const from = all.length ? (pageNo - 1) * PER + 1 : 0, to = (pageNo - 1) * PER + shown.length;
  let p = `<button id="prev" data-target="prev" ${pageNo === 1 ? 'disabled' : ''}>‹ Prev</button>`;
  for (let i = 1; i <= pages; i++)
    p += `<button data-page="${i}" data-target="page_${i}" class="${i === pageNo ? 'cur' : ''}">${i}</button>`;
  p += `<button id="next" data-target="next" ${pageNo === pages ? 'disabled' : ''}>Next ›</button>`;
  p += `<span class="muted" style="margin-left: 10px">Showing ${from}–${to} of ${all.length}</span>`;
  const pager = document.getElementById('pager');
  pager.innerHTML = p;
  pager.querySelectorAll('[data-page]').forEach(b => b.onclick = () => { pageNo = +b.dataset.page; render(); });
  document.getElementById('prev').onclick = () => { pageNo--; render(); };
  document.getElementById('next').onclick = () => { pageNo++; render(); };
  report({promoted: [...promoted], page: pageNo, filter, sort: sortName()});
  layout();
}
function sortBy(k) {
  if (sortKey === k) sortDir = sortDir === 'asc' ? 'desc' : 'asc'; else { sortKey = k; sortDir = 'asc'; }
  pageNo = 1; render();
}
document.getElementById('s_name').onclick = () => sortBy('name');
document.getElementById('s_salary').onclick = () => sortBy('salary');
document.getElementById('dept').onchange = e => { filter = e.target.value; pageNo = 1; render(); };
render();
""",
        EMP=HR_EMPLOYEES,
    ),
)

DESKTOP_PAGES = {"register": REGISTER, "shop": SHOP, "wiki": WIKI, "hr": HR}
