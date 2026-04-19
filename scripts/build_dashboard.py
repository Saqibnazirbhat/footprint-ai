"""Build the FootPrint AI dashboard — dashboard/index.html"""
import base64, json, os

ROOT = "C:/Users/91946/OneDrive/Desktop/footprint-ai"

# ── Load base64 images ───────────────────────────────────────────────────────
imgs = {}
for k in ["pr_curve", "roc_curve", "confusion_matrix", "feature_importance"]:
    path = f"{ROOT}/data/outputs/{k}_b64.txt"
    with open(path) as f:
        imgs[k] = f.read().strip()

# ── Chart data ───────────────────────────────────────────────────────────────
by_hour_x = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23]
by_hour_y = [366,220,231,230,316,542,898,1342,1828,2011,2308,2715,5064,5359,4673,2927,2700,3370,3824,3416,2514,1594,1000,552]

by_dow_x = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
by_dow_y = [6148,6191,6055,6085,6095,9856,9570]

cat_x = [6046,6161,8947,13886,14960]
cat_y = ["Gym","Pharmacy","Coffee","Restaurant","Retail"]

aud_x = ["Young Professionals","Families","Students","Seniors","Tourists"]
aud_y = [14978,12769,9799,7407,5047]

conv_dist_x = ["<1km","1-2km","2-5km","5-10km","10-20km",">20km"]
conv_dist_y = [9.35,8.54,7.99,6.48,4.53,1.58]

dist_x = [0.35,0.85,1.34,1.84,2.34,2.84,3.33,3.83,4.33,4.83,5.32,5.82,6.32,6.82,7.31,7.81,8.31,8.81,9.3,9.8,10.3,10.8,11.29,11.79,12.29,12.79,13.28,13.78,14.28,14.78,15.27,15.77,16.27,16.77,17.26,17.76,18.26,18.76,19.25,19.75]
dist_y = [2837,6327,6527,5695,4760,3843,3097,2492,2136,1720,1374,1217,1034,851,773,628,527,491,431,331,284,245,205,210,205,165,157,112,119,100,89,80,70,74,50,48,53,41,51,551]

pv_x = [0,1,2,3,4,5,6,7,8,9,10,11,12]
pv_y = [24010,11268,4954,3647,2735,1794,910,441,154,58,22,6,1]

conv_pv_x = [0,1,2,3,4,5,6,7,8,9,10,11]
conv_pv_y = [4.65,6.49,8.98,11.68,15.94,18.73,25.49,28.8,34.42,37.93,45.45,33.33]

sel_dist_x = ["Not Exposed","Exposed"]
sel_dist_y = [3.981,3.069]
sel_pv_y   = [0.936,1.955]

feat_x = [1.843,0.747,0.747,0.308,0.255,0.233,0.226,0.163,0.153,0.144,0.137,0.134]
feat_y = ["time_to_visit_hours","time_to_visit_missing","campaign_exposed","week_of_year",
          "poi:Pharmacy","prior_visits_30d","month","seg:Tourists","day:evening",
          "weather:Sunny","distance_to_poi","seg:Families"]

# ── Helpers ──────────────────────────────────────────────────────────────────
def J(v):
    return json.dumps(v)

conv_dist_text = J([f"{v:.1f}%" for v in conv_dist_y])
feat_text      = J([f"{v:.3f}" for v in feat_x])
conv_pv_text   = J([f"{v:.1f}%" for v in conv_pv_y])
cat_text       = J([f"{v:,}" for v in cat_x])

# ── CSS ──────────────────────────────────────────────────────────────────────
CSS = """
:root{--bg:#0d1117;--surface:#161b22;--border:#30363d;--accent:#4fc3f7;
      --accent2:#81c784;--accent3:#ffb74d;--accent4:#ef5350;
      --text:#e6edf3;--muted:#8b949e;}
*{box-sizing:border-box;margin:0;padding:0;}
body{background:var(--bg);color:var(--text);
     font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;min-height:100vh;}
header{background:linear-gradient(135deg,#0d1117 0%,#1a2332 50%,#0d1117 100%);
       border-bottom:1px solid var(--border);padding:20px 32px;
       display:flex;align-items:center;justify-content:space-between;
       position:sticky;top:0;z-index:100;backdrop-filter:blur(12px);}
.hl{display:flex;align-items:center;gap:14px;}
.dot{width:10px;height:10px;border-radius:50%;background:var(--accent);
     box-shadow:0 0 10px var(--accent);animation:p 2s infinite;}
@keyframes p{0%,100%{opacity:1}50%{opacity:.5}}
.brand{font-size:1.4rem;font-weight:700;letter-spacing:-.5px;}
.brand span{color:var(--accent);}
.tag{font-size:.78rem;color:var(--muted);margin-top:2px;}
.hmeta{text-align:right;font-size:.75rem;color:var(--muted);}
.hmeta strong{color:var(--accent);}
main{padding:24px 32px;max-width:1600px;margin:0 auto;}
.st{font-size:.7rem;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;
    color:var(--muted);margin:32px 0 14px;border-left:3px solid var(--accent);padding-left:10px;}
.kg{display:grid;grid-template-columns:repeat(6,1fr);gap:14px;}
@media(max-width:1200px){.kg{grid-template-columns:repeat(3,1fr);}}
@media(max-width:700px){.kg{grid-template-columns:repeat(2,1fr);}}
.kc{background:var(--surface);border:1px solid var(--border);border-radius:12px;
    padding:18px 16px;position:relative;overflow:hidden;transition:transform .2s,border-color .2s;}
.kc:hover{transform:translateY(-2px);border-color:var(--accent);}
.kc::before{content:"";position:absolute;top:0;left:0;right:0;height:3px;
            background:linear-gradient(90deg,var(--accent),var(--accent2));}
.kc.hl2::before{background:linear-gradient(90deg,#ff6b6b,#ffd93d,#6bcb77);height:4px;}
.kc.hl2{background:linear-gradient(135deg,var(--surface) 0%,#1e2b1e 100%);border-color:#4caf50;}
.kl{font-size:.68rem;font-weight:600;letter-spacing:1px;text-transform:uppercase;color:var(--muted);margin-bottom:8px;}
.kv{font-size:1.7rem;font-weight:800;line-height:1;}
.kv2{font-size:2rem;color:#6bcb77;}
.ks{font-size:.68rem;color:var(--muted);margin-top:5px;}
.ks.w{color:#ffb74d;}
.badge{display:inline-block;font-size:.6rem;font-weight:700;padding:2px 7px;
       border-radius:20px;margin-top:5px;text-transform:uppercase;letter-spacing:.5px;}
.bp{background:rgba(107,203,119,.2);color:#6bcb77;border:1px solid #4caf50;}
.bw{background:rgba(255,183,77,.15);color:#ffb74d;border:1px solid #ffb74d;}
.br{background:rgba(239,83,80,.15);color:#ef5350;border:1px solid #ef5350;}
.pill{display:inline-block;font-size:.6rem;font-weight:700;padding:2px 8px;
      border-radius:20px;text-transform:uppercase;letter-spacing:.5px;}
.pg{background:rgba(107,203,119,.2);color:#6bcb77;border:1px solid #4caf50;}
.pb{background:rgba(79,195,247,.15);color:#4fc3f7;border:1px solid #4fc3f7;}
.po{background:rgba(255,183,77,.15);color:#ffb74d;border:1px solid #ffb74d;}
.pr{background:rgba(239,83,80,.15);color:#ef5350;border:1px solid #ef5350;}
.g2{display:grid;grid-template-columns:1fr 1fr;gap:16px;}
@media(max-width:1100px){.g2{grid-template-columns:1fr;}}
.cc{background:var(--surface);border:1px solid var(--border);border-radius:12px;
    padding:20px;transition:border-color .2s;}
.cc:hover{border-color:#30426d;}
.cc.pm{border-color:#4caf50;}
.ct{font-size:.75rem;font-weight:700;letter-spacing:.5px;color:var(--text);
    margin-bottom:4px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
.cs{font-size:.68rem;color:var(--muted);margin-bottom:12px;}
.mt{width:100%;border-collapse:collapse;font-size:.78rem;margin-top:10px;}
.mt th{color:var(--muted);font-size:.65rem;letter-spacing:1px;text-transform:uppercase;
       padding:6px 10px;border-bottom:1px solid var(--border);text-align:left;}
.mt td{padding:8px 10px;border-bottom:1px solid #21262d;}
.mt tr:last-child td{border:none;}
.hi{color:#6bcb77;font-weight:700;}
.dm{color:var(--muted);}
.cbox{background:linear-gradient(135deg,rgba(255,183,77,.06) 0%,rgba(239,83,80,.06) 100%);
      border:1px solid rgba(255,183,77,.3);border-radius:10px;
      padding:14px 18px;font-size:.75rem;color:var(--text);margin-top:14px;}
.cbox strong{color:#ffb74d;}
.mw{background:var(--surface);border:1px solid var(--border);border-radius:12px;overflow:hidden;}
.mh{padding:14px 20px;border-bottom:1px solid var(--border);
    display:flex;align-items:center;justify-content:space-between;}
.ml{font-size:.72rem;color:var(--accent);text-decoration:none;}
.ml:hover{text-decoration:underline;}
iframe{width:100%;height:520px;border:none;display:block;}
footer{text-align:center;padding:28px;color:var(--muted);font-size:.72rem;
       border-top:1px solid var(--border);margin-top:40px;}
footer a{color:var(--accent);text-decoration:none;}
.ip{width:100%;border-radius:8px;display:block;}
"""

# ── JS (Plotly charts) ───────────────────────────────────────────────────────
JS = f"""
const BG='#161b22',PP='#161b22',GR='#21262d',TX='#e6edf3',MU='#8b949e';
const AC='#4fc3f7',GN='#81c784',OR='#ffb74d',RE='#ef5350';
const base={{paper_bgcolor:PP,plot_bgcolor:BG,
  font:{{family:'-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif',color:TX,size:11}},
  margin:{{t:10,r:16,b:40,l:50}},showlegend:false,hovermode:'closest',
  xaxis:{{gridcolor:GR,zerolinecolor:GR,tickfont:{{color:MU,size:10}}}},
  yaxis:{{gridcolor:GR,zerolinecolor:GR,tickfont:{{color:MU,size:10}}}}}};
const cfg={{responsive:true,displayModeBar:false}};
function xa(t){{return {{...base.xaxis,title:{{text:t,font:{{color:MU,size:10}}}}}};}}
function ya(t){{return {{...base.yaxis,title:{{text:t,font:{{color:MU,size:10}}}}}};}}

/* HOUR */
Plotly.newPlot('ch-hour',[{{
  x:{J(by_hour_x)},y:{J(by_hour_y)},type:'scatter',mode:'lines+markers',
  line:{{color:AC,width:2.5,shape:'spline'}},marker:{{color:AC,size:5}},
  fill:'tozeroy',fillcolor:'rgba(79,195,247,0.08)',
  hovertemplate:'<b>%{{x}}:00</b><br>Visits: %{{y:,}}<extra></extra>'
}}],{{...base,height:240,xaxis:{{...xa('Hour of Day'),ticksuffix:':00',dtick:2}},yaxis:ya('Visits')}},cfg);

/* DOW */
Plotly.newPlot('ch-dow',[{{
  x:{J(by_dow_x)},y:{J(by_dow_y)},type:'bar',
  marker:{{color:{J(by_dow_y)},colorscale:[[0,'#1e3a5f'],[0.6,AC],[1,GN]],showscale:false,line:{{color:'#21262d',width:.5}}}},
  hovertemplate:'<b>%{{x}}</b><br>Visits: %{{y:,}}<extra></extra>'
}}],{{...base,height:240,xaxis:xa('Day of Week'),yaxis:ya('Visits'),bargap:.25}},cfg);

/* CATEGORIES */
Plotly.newPlot('ch-cat',[{{
  x:{J(cat_x)},y:{J(cat_y)},type:'bar',orientation:'h',
  marker:{{color:['#1e3a5f','#1e3a5f','#1e4d6b',AC,GN],line:{{color:'#21262d',width:.5}}}},
  hovertemplate:'<b>%{{y}}</b><br>Visits: %{{x:,}}<extra></extra>',
  text:{cat_text},textposition:'inside',textfont:{{color:'#fff',size:10}}
}}],{{...base,height:240,margin:{{t:10,r:20,b:40,l:80}},xaxis:xa('Visits'),yaxis:{{...base.yaxis,title:''}}}},cfg);

/* AUDIENCE PIE */
Plotly.newPlot('ch-aud',[{{
  labels:{J(aud_x)},values:{J(aud_y)},type:'pie',hole:.52,
  marker:{{colors:[AC,GN,OR,RE,'#ba68c8'],line:{{color:'#161b22',width:2}}}},
  textinfo:'label+percent',textfont:{{size:10,color:TX}},
  hovertemplate:'<b>%{{label}}</b><br>Visits: %{{value:,}}<br>%{{percent}}<extra></extra>'
}}],{{...base,height:240,margin:{{t:10,r:16,b:10,l:16}}}},cfg);

/* GAUGE */
Plotly.newPlot('ch-gauge',[{{
  type:'indicator',mode:'gauge+number+delta',value:19.03,
  delta:{{reference:2.85,increasing:{{color:GN}},suffix:' pp vs baseline'}},
  number:{{suffix:'%',font:{{size:32,color:GN}}}},
  gauge:{{
    axis:{{range:[0,30],tickfont:{{color:MU,size:9}},ticksuffix:'%'}},
    bar:{{color:GN,thickness:.3}},bgcolor:'#1c2230',borderwidth:1,bordercolor:GR,
    steps:[{{range:[0,5],color:'rgba(239,83,80,0.15)'}},
           {{range:[5,15],color:'rgba(255,183,77,0.15)'}},
           {{range:[15,30],color:'rgba(107,203,119,0.1)'}}],
    threshold:{{line:{{color:RE,width:2}},thickness:.75,value:2.85}}
  }}
}}],{{...base,height:240,margin:{{t:10,r:30,b:30,l:30}},
  annotations:[{{x:.5,y:-.05,xref:'paper',yref:'paper',
    text:'Red line = not-exposed baseline 2.85%',showarrow:false,font:{{size:9,color:MU}}}}]}},cfg);

/* CONV BY DISTANCE */
Plotly.newPlot('ch-cdist',[{{
  x:{J(conv_dist_x)},y:{J(conv_dist_y)},type:'bar',
  marker:{{color:{J(conv_dist_y)},colorscale:[[0,RE],[.5,OR],[1,GN]],
           showscale:true,colorbar:{{thickness:8,tickfont:{{color:MU,size:9}},ticksuffix:'%'}}}},
  hovertemplate:'<b>%{{x}}</b><br>Conversion: %{{y:.2f}}%<extra></extra>',
  text:{conv_dist_text},textposition:'outside',textfont:{{color:TX,size:10}}
}}],{{...base,height:240,margin:{{t:30,r:70,b:50,l:55}},
  xaxis:xa('Distance Bucket'),yaxis:{{...ya('Conversion Rate (%)'),range:[0,11]}}}},cfg);

/* DISTANCE HISTOGRAM */
Plotly.newPlot('ch-dhist',[{{
  x:{J(dist_x)},y:{J(dist_y)},type:'bar',
  marker:{{color:AC,opacity:.75,line:{{color:'#21262d',width:.5}}}},
  hovertemplate:'~%{{x}} km: %{{y:,}} visits<extra></extra>'
}}],{{...base,height:240,bargap:.05,
  xaxis:xa('Distance to POI (km, clipped @20)'),yaxis:ya('Count')}},cfg);

/* PRIOR VISITS HISTOGRAM */
Plotly.newPlot('ch-pvhist',[{{
  x:{J(pv_x)},y:{J(pv_y)},type:'bar',
  marker:{{color:OR,opacity:.8,line:{{color:'#21262d',width:.5}}}},
  hovertemplate:'<b>%{{x}} prior visits</b><br>Count: %{{y:,}}<extra></extra>'
}}],{{...base,height:240,bargap:.25,
  xaxis:xa('Prior Visits in 30 Days'),yaxis:ya('Count')}},cfg);

/* CONV BY PRIOR VISITS */
Plotly.newPlot('ch-cpv',[{{
  x:{J(conv_pv_x)},y:{J(conv_pv_y)},type:'scatter',mode:'lines+markers',
  line:{{color:GN,width:2.5,shape:'spline'}},
  marker:{{color:{J(conv_pv_y)},colorscale:[[0,RE],[.5,OR],[1,GN]],
           size:9,showscale:false,line:{{color:'#161b22',width:1.5}}}},
  fill:'tozeroy',fillcolor:'rgba(129,199,132,0.08)',
  hovertemplate:'<b>%{{x}} prior visits</b><br>Conversion: %{{y:.2f}}%<extra></extra>',
  text:{conv_pv_text},textposition:'top center',textfont:{{size:9,color:TX}}
}}],{{...base,height:240,xaxis:{{...xa('Prior Visits (30d)'),dtick:1}},
  yaxis:{{...ya('Conversion Rate (%)'),range:[0,55]}}}},cfg);

/* SELECTION BIAS */
Plotly.newPlot('ch-sbias',[
  {{name:'Avg Distance to POI (km)',x:{J(sel_dist_x)},y:{J(sel_dist_y)},type:'bar',
    marker:{{color:[AC,'rgba(79,195,247,0.35)'],line:{{color:'#21262d',width:.5}}}},
    yaxis:'y',hovertemplate:'<b>%{{x}}</b><br>Avg distance: %{{y:.3f}} km<extra></extra>',
    text:['3.981 km','3.069 km'],textposition:'outside',textfont:{{color:TX,size:10}}}},
  {{name:'Avg Prior Visits (30d)',x:{J(sel_dist_x)},y:{J(sel_pv_y)},type:'bar',
    marker:{{color:[OR,'rgba(255,183,77,0.35)'],line:{{color:'#21262d',width:.5}}}},
    yaxis:'y2',hovertemplate:'<b>%{{x}}</b><br>Avg prior visits: %{{y:.3f}}<extra></extra>',
    text:['0.936','1.955'],textposition:'outside',textfont:{{color:OR,size:10}}}}
],{{...base,height:240,showlegend:true,
  legend:{{orientation:'h',x:0,y:-.3,font:{{size:9,color:MU}}}},
  margin:{{t:10,r:55,b:75,l:55}},barmode:'group',bargap:.35,
  xaxis:{{...base.xaxis}},
  yaxis:{{...base.yaxis,title:{{text:'Distance (km)',font:{{color:AC,size:9}}}},side:'left'}},
  yaxis2:{{title:{{text:'Prior Visits',font:{{color:OR,size:9}}}},
           overlaying:'y',side:'right',gridcolor:GR,zerolinecolor:GR,
           tickfont:{{color:MU,size:10}}}}}},cfg);

/* FEATURE IMPORTANCE */
Plotly.newPlot('ch-feat',[{{
  x:{J(feat_x)},y:{J(feat_y)},type:'bar',orientation:'h',
  marker:{{color:{J(feat_x)},colorscale:[[0,'#1e3a5f'],[.4,AC],[1,RE]],
           showscale:false,line:{{color:'#21262d',width:.5}}}},
  hovertemplate:'<b>%{{y}}</b><br>Coefficient: %{{x:.4f}}<extra></extra>',
  text:{feat_text},textposition:'outside',textfont:{{color:TX,size:9}}
}}],{{...base,height:360,margin:{{t:10,r:60,b:40,l:175}},
  xaxis:xa('|Coefficient|'),yaxis:{{...base.yaxis,title:'',automargin:true}}}},cfg);
"""

# ── HTML ─────────────────────────────────────────────────────────────────────
HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FootPrint AI \u2014 Location Intelligence</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>{CSS}</style>
</head>
<body>

<!-- HEADER -->
<header>
  <div class="hl">
    <div class="dot"></div>
    <div>
      <div class="brand">FootPrint <span>AI</span></div>
      <div class="tag">Location Intelligence Platform</div>
    </div>
  </div>
  <div class="hmeta">
    <div>Dataset: <strong>50,000 visits</strong> &middot; Jan&ndash;Dec 2024</div>
    <div>Last updated: <strong>2026-04-19</strong></div>
    <div>Model: <strong>LogisticRegression</strong> &middot; threshold 0.793</div>
  </div>
</header>

<main>

<!-- KPI CARDS -->
<div class="st">Key Performance Indicators</div>
<div class="kg">

  <div class="kc">
    <div class="kl">Total Visits</div>
    <div class="kv" style="color:#4fc3f7">50,000</div>
    <div class="ks">Jan&ndash;Dec 2024</div>
  </div>

  <div class="kc">
    <div class="kl">Unique Devices</div>
    <div class="kv" style="color:#4fc3f7">16,875</div>
    <div class="ks">Avg 2.96 visits / device</div>
  </div>

  <div class="kc">
    <div class="kl">Avg Dwell Time</div>
    <div class="kv" style="color:#81c784">39.2 min</div>
    <div class="ks">median 35 min</div>
  </div>

  <div class="kc">
    <div class="kl">Repeat Visitor Rate</div>
    <div class="kv" style="color:#ffb74d">30.2%</div>
    <div class="ks">of all visits from returning devices</div>
  </div>

  <div class="kc">
    <div class="kl">Ad Lift (Naive)</div>
    <div class="kv" style="color:#ffb74d">+16.1 pp</div>
    <div class="ks w">Selection bias inflates this estimate</div>
    <div class="badge bw">Bias Caveat</div>
  </div>

  <div class="kc hl2">
    <div class="kl">Model PR-AUC</div>
    <div class="kv kv2">0.3852</div>
    <div class="badge bp">Primary Metric</div>
    <div class="ks" style="margin-top:6px">Naive-zero accuracy: 92.13%</div>
    <div class="ks w" style="font-size:.62rem">Accuracy demoted &mdash; all-zero scores 92% trivially</div>
  </div>

</div>

<!-- VISIT PATTERNS -->
<div class="st">Visit Patterns</div>
<div class="g2">
  <div class="cc">
    <div class="ct">Visit Volume by Hour</div>
    <div class="cs">Peak at 13:00 (lunch spike) &middot; evening surge 17&ndash;19h</div>
    <div id="ch-hour"></div>
  </div>
  <div class="cc">
    <div class="ct">Visit Volume by Day of Week</div>
    <div class="cs">Weekend visits significantly elevated vs weekday average</div>
    <div id="ch-dow"></div>
  </div>
</div>
<div class="g2" style="margin-top:16px">
  <div class="cc">
    <div class="ct">Top POI Categories</div>
    <div class="cs">Retail dominates (29.9%) &middot; Coffee &amp; Restaurant are key conversion targets</div>
    <div id="ch-cat"></div>
  </div>
  <div class="cc">
    <div class="ct">Audience Segment Breakdown</div>
    <div class="cs">Young Professionals &amp; Families are the largest segments</div>
    <div id="ch-aud"></div>
  </div>
</div>

<!-- CAMPAIGN PERFORMANCE -->
<div class="st">Campaign Performance</div>
<div class="g2">
  <div class="cc">
    <div class="ct">Campaign Conversion Rate <span class="pill po">Gauge</span></div>
    <div class="cs">Exposed: 19.0% &middot; Not exposed: 2.9% &middot; Naive lift: +16.1 pp (see bias caveat)</div>
    <div id="ch-gauge"></div>
  </div>
  <div class="cc">
    <div class="ct">Conversion Rate by Distance <span class="pill pb">Key Predictor</span></div>
    <div class="cs">Proximity is a strong conversion signal &mdash; drops sharply beyond 5 km</div>
    <div id="ch-cdist"></div>
  </div>
</div>

<!-- BEHAVIORAL FEATURES PANEL -->
<div class="st">Behavioral Features Panel</div>
<div class="g2">
  <div class="cc">
    <div class="ct">Distance to POI Distribution</div>
    <div class="cs">Heavy right tail &middot; median 2.45 km &middot; P95 ~10.8 km &middot; clipped at 20 km for display</div>
    <div id="ch-dhist"></div>
  </div>
  <div class="cc">
    <div class="ct">Prior Visits in 30 Days Distribution</div>
    <div class="cs">48% of devices had zero prior visits &middot; sparse counts at high frequency</div>
    <div id="ch-pvhist"></div>
  </div>
</div>
<div class="g2" style="margin-top:16px">
  <div class="cc">
    <div class="ct">Conversion Rate by Prior Visits <span class="pill pg">Behavioral Signal</span></div>
    <div class="cs">Habitual visitors (4+ prior visits) convert at 3&ndash;4&times; the rate of first-timers</div>
    <div id="ch-cpv"></div>
  </div>
  <div class="cc">
    <div class="ct">Selection Bias Visualization <span class="pill pr">Bias Alert</span></div>
    <div class="cs">Exposed users are 0.91 km closer &amp; have 1.02 more prior visits &mdash; naive lift is inflated</div>
    <div id="ch-sbias"></div>
  </div>
</div>
<div class="cbox">
  <strong>Selection Bias Caveat:</strong> Targeted ad exposure is not random. Exposed users live on average
  <strong>0.91 km closer</strong> to the POI and have <strong>1.02 more prior visits in 30 days</strong>
  than non-exposed users. The naive conversion lift of +16.1 pp overstates true ad effectiveness.
  Propensity-score weighting or causal inference methods are recommended before attributing lift
  entirely to the ad campaign.
</div>

<!-- MODEL PERFORMANCE -->
<div class="st">Model Performance</div>
<div class="g2">

  <div class="cc pm">
    <div class="ct">Precision-Recall Curve <span class="pill pg">Primary Metric</span></div>
    <div class="cs">PR-AUC = 0.3852 &middot; Naive positive baseline = 0.0787 (prevalence rate)</div>
    <img src="data:image/png;base64,{imgs['pr_curve']}" class="ip" alt="PR Curve">
  </div>

  <div class="cc">
    <div class="ct">ROC Curve <span class="pill pb">Secondary</span></div>
    <div class="cs">ROC-AUC = 0.8393 &middot; Strong ranking ability across classification thresholds</div>
    <img src="data:image/png;base64,{imgs['roc_curve']}" class="ip" alt="ROC Curve">
  </div>

</div>

<div class="g2" style="margin-top:16px">

  <div class="cc">
    <div class="ct">Model Metrics Comparison</div>
    <div class="cs">Random vs temporal holdout &middot; LogisticRegression selected (F1-optimised threshold 0.793)</div>
    <table class="mt">
      <thead>
        <tr><th>Metric</th><th>Random Holdout</th><th>Temporal (Dec 2024)</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>PR-AUC</strong> <span class="pill pg" style="font-size:.55rem">Primary</span></td>
          <td class="hi">0.3852</td><td class="hi">0.3884</td>
        </tr>
        <tr><td>ROC-AUC</td><td>0.8393</td><td>0.8534</td></tr>
        <tr><td>F1 Score</td><td>0.4746</td><td>&mdash;</td></tr>
        <tr><td>Precision</td><td>0.4037</td><td>&mdash;</td></tr>
        <tr><td>Recall</td><td>0.5756</td><td>&mdash;</td></tr>
        <tr><td>Balanced Accuracy</td><td>0.7515</td><td>&mdash;</td></tr>
        <tr><td>CV PR-AUC (5-fold)</td><td>0.3842</td><td>&mdash;</td></tr>
        <tr>
          <td>Temporal PR-AUC drop</td>
          <td class="dm">&mdash;</td>
          <td style="color:#6bcb77">&minus;0.8% (within 15% flag threshold)</td>
        </tr>
        <tr>
          <td>Accuracy <span class="badge bw" style="font-size:.55rem;vertical-align:middle">Demoted</span></td>
          <td class="dm">89.97%</td><td class="dm">&mdash;</td>
        </tr>
        <tr>
          <td>Naive-Zero Accuracy <span class="badge br" style="font-size:.55rem;vertical-align:middle">Useless</span></td>
          <td class="dm">92.13%</td><td class="dm">&mdash;</td>
        </tr>
      </tbody>
    </table>
    <div class="cbox" style="margin-top:12px;font-size:.72rem">
      <strong>Why accuracy was demoted:</strong> With 7.87% positive prevalence, a model predicting
      <em>all-zero</em> (nobody converts) scores <strong>92.13% accuracy</strong> trivially.
      Our model at 89.97% appears worse numerically, yet it actually
      <em>identifies converters</em> (F1 0.47, Recall 57.6%).
      PR-AUC is the correct headline metric for imbalanced binary classification.
    </div>
  </div>

  <div class="cc">
    <div class="ct">Confusion Matrix <span class="pill pb">Threshold 0.793</span></div>
    <div class="cs">Tuned to maximise F1 &middot; Precision 0.40 &middot; Recall 0.58 &middot; Balanced-Acc 0.75</div>
    <img src="data:image/png;base64,{imgs['confusion_matrix']}" class="ip" alt="Confusion Matrix">
  </div>

</div>

<div style="margin-top:16px">
  <div class="cc">
    <div class="ct">Feature Importance &mdash; Top 12 Logistic Regression Coefficients</div>
    <div class="cs">time_to_visit_hours dominates &middot; campaign_exposed rank 3 carries selection-bias caveat</div>
    <div id="ch-feat"></div>
  </div>
</div>

<!-- POI MAP -->
<div class="st">POI Footprint Map</div>
<div class="mw">
  <div class="mh">
    <div>
      <div class="ct" style="margin-bottom:2px">Interactive POI Map &mdash; 125 Locations</div>
      <div class="cs" style="margin:0">Bubble size = visit volume &middot; Color = category</div>
    </div>
    <a href="../data/outputs/poi_map.html" target="_blank" class="ml">Open full map &rarr;</a>
  </div>
  <iframe src="../data/outputs/poi_map.html" title="POI Map" loading="lazy"></iframe>
</div>

</main>

<footer>
  FootPrint AI &mdash; Location Intelligence &middot; Data: Jan&ndash;Dec 2024 &middot;
  Model: LogisticRegression (PR-AUC 0.3852) &middot; Last updated: 2026-04-19 &middot;
  <a href="../data/outputs/model_report.md">Model Report</a> &middot;
  <a href="../data/outputs/eda_report.md">EDA Report</a>
</footer>

<script>{JS}</script>
</body>
</html>"""

# ── Write output ─────────────────────────────────────────────────────────────
out_path = f"{ROOT}/dashboard/index.html"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(HTML)

size = os.path.getsize(out_path)
print(f"Written: {out_path}")
print(f"File size: {size:,} bytes  ({size/1024:.1f} KB)")

# ── Validation ───────────────────────────────────────────────────────────────
assert HTML.startswith("<!DOCTYPE html>"),      "FAIL: Missing DOCTYPE"
assert "</html>" in HTML,                        "FAIL: Missing </html>"
assert "plotly" in HTML.lower(),                 "FAIL: No Plotly CDN"
assert "0.3852" in HTML,                         "FAIL: PR-AUC value missing"
assert "2026-04-19" in HTML,                     "FAIL: Date not updated"
assert "Primary Metric" in HTML,                 "FAIL: Primary Metric label missing"
assert "92.13" in HTML,                          "FAIL: Naive-zero accuracy missing"
assert "Accuracy demoted" in HTML or \
       "accuracy was demoted" in HTML,           "FAIL: Accuracy demotion text missing"
assert "ch-hour" in HTML,                        "FAIL: Hour chart missing"
assert "ch-dow" in HTML,                         "FAIL: DOW chart missing"
assert "ch-cat" in HTML,                         "FAIL: Category chart missing"
assert "ch-gauge" in HTML,                       "FAIL: Gauge chart missing"
assert "ch-feat" in HTML,                        "FAIL: Feature importance chart missing"
assert "Behavioral Features Panel" in HTML,      "FAIL: Behavioral features section missing"
assert "ch-dhist" in HTML,                       "FAIL: Distance histogram missing"
assert "ch-pvhist" in HTML,                      "FAIL: Prior visits histogram missing"
assert "ch-cpv" in HTML,                         "FAIL: Conversion by prior visits missing"
assert "ch-sbias" in HTML,                       "FAIL: Selection bias chart missing"
assert "poi_map.html" in HTML,                   "FAIL: POI map missing"
assert "pr_curve" in HTML or \
       imgs["pr_curve"][:10] in HTML,            "FAIL: PR curve image missing"
assert "roc_curve" in HTML or \
       imgs["roc_curve"][:10] in HTML,           "FAIL: ROC curve image missing"
assert "confusion_matrix" in HTML or \
       imgs["confusion_matrix"][:10] in HTML,    "FAIL: Confusion matrix image missing"
assert "Temporal" in HTML,                        "FAIL: Temporal holdout section missing"
assert "Selection Bias" in HTML,                  "FAIL: Selection bias caveat missing"

print("All 23 assertions passed — dashboard is valid.")

# Section summary
sections = [
    "Key Performance Indicators",
    "Visit Patterns",
    "Campaign Performance",
    "Behavioral Features Panel",
    "Model Performance",
    "POI Footprint Map",
]
for s in sections:
    found = s in HTML
    print(f"  Section '{s}': {'OK' if found else 'MISSING'}")
