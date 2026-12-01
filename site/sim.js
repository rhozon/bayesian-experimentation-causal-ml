/* Interactive part of the Bayesian experimentation case. Plain JavaScript + Chart.js, from data.json
   (python -m abx.cli all; python tools/export_site.py site). The Bayesian calculations are a port of
   abx/bayes.py and are checked against it (tests/check_js.js). */
(function () {
  'use strict';
  var B = {};
  var LG = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  B.lgamma = function (x) {
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - B.lgamma(1 - x);
    x -= 1; var a = LG[0], t = x + 7.5;
    for (var i = 1; i < 9; i++) a += LG[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  };
  B.lbeta = function (a, b) { return B.lgamma(a) + B.lgamma(b) - B.lgamma(a + b); };
  function pGreater(a1, b1, a2, b2) {
    // the terms rise to one peak and fall: start there and walk both ways by their ratio, so large samples stay fast
    var N = a1 + b1 + b2, m = Math.min(a2 - 1, Math.max(0, Math.ceil((a1 * b2 - N) / (b1 + 1))));
    var t0 = Math.exp(B.lbeta(a1 + m, b1 + b2) - Math.log(b2 + m) - B.lbeta(1 + m, b2) - B.lbeta(a1, b1)), s = t0, t = t0, i;
    for (i = m; i < a2 - 1 && t > 1e-22 * t0; i++) { t *= (a1 + i) / (N + i) * ((b2 + i) / (1 + i)); s += t; }
    for (t = t0, i = m; i > 0 && t > 1e-22 * t0; i--) { t *= (N + i - 1) / (a1 + i - 1) * (i / (b2 + i - 1)); s += t; }
    return s;
  }
  B.probBBeatsA = function (ca, na, cb, nb) { return pGreater(1 + ca, 1 + na - ca, 1 + cb, 1 + nb - cb); };
  B.expectedLoss = function (ca, na, cb, nb) {
    var aA = 1 + ca, bA = 1 + na - ca, aB = 1 + cb, bB = 1 + nb - cb, mA = aA / (aA + bA), mB = aB / (aB + bB);
    var la = mB * pGreater(aA, bA, aB + 1, bB) - mA * pGreater(aA + 1, bA, aB, bB);
    return [la, la - (mB - mA)];
  };
  B.posteriorDiff = function (ca, na, cb, nb) {
    function mv(c, n) { var a = 1 + c, b = 1 + n - c; return [a / (a + b), a * b / ((a + b) * (a + b) * (a + b + 1))]; }
    var A = mv(ca, na), Bb = mv(cb, nb);
    return [Bb[0] - A[0], Math.sqrt(A[1] + Bb[1])];
  };
  B.rope = function (ca, na, cb, nb, rope) {
    var p = B.posteriorDiff(ca, na, cb, nb), lo = p[0] - 1.96 * p[1], hi = p[0] + 1.96 * p[1], d;
    if (-rope <= lo && hi <= rope) d = 'equivalent'; else if (lo > rope) d = 'B better'; else if (hi < -rope) d = 'A better'; else d = 'undecided';
    return {diff: p[0], lo: lo, hi: hi, decision: d};
  };
  B.srm = function (na, nb) {
    var n = na + nb;
    return Math.exp(-Math.log(n + 1) - (B.lgamma(n + 1) - B.lgamma(na + 1) - B.lgamma(nb + 1) - n * Math.log(2)));
  };
  // standard normal cdf (W. J. Cody's rational approximation via erfc, double precision)
  function erfc(x) {
    var z = Math.abs(x), t = 1 / (1 + 0.5 * z);
    var r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? r : 2 - r;
  }
  B.ncdf = function (x) { return 0.5 * erfc(-x / Math.SQRT2); };
  B.nppf = function (p) { var lo = -40, hi = 40; for (var i = 0; i < 200; i++) { var m = (lo + hi) / 2; if (B.ncdf(m) < p) lo = m; else hi = m; } return (lo + hi) / 2; };
  B.mixtureProbPositive = function (x, se, pr) {
    var comps = [[pr.pi, pr.tau_small], [1 - pr.pi, pr.tau_big]], w = 0, s = 0;
    comps.forEach(function (c) {
      var t = c[1], s2 = t * t + se * se, wk = c[0] * Math.exp(-x * x / (2 * s2)) / Math.sqrt(s2);
      var m = x * t * t / s2, v = t * t * se * se / s2;
      w += wk; s += wk * B.ncdf(m / Math.sqrt(v));
    });
    return s / w;
  };
  B.mixturePosteriorMean = function (x, se, pr) {
    var comps = [[pr.pi, pr.tau_small], [1 - pr.pi, pr.tau_big]], w = 0, s = 0;
    comps.forEach(function (c) { var t = c[1], s2 = t * t + se * se, wk = c[0] * Math.exp(-x * x / (2 * s2)) / Math.sqrt(s2); w += wk; s += wk * x * t * t / s2; });
    return s / w;
  };
  B.assuranceFlat = function (trueDiff, se, prob) { return 1 - B.ncdf((B.nppf(prob) * se - trueDiff) / se); };
  B.assuranceMixture = function (trueDiff, se, pr, prob) {
    var lo = 0, hi = 20 * se + 10 * pr.tau_big;
    for (var i = 0; i < 100; i++) { var m = (lo + hi) / 2; if (B.mixtureProbPositive(m, se, pr) > prob) hi = m; else lo = m; }
    return 1 - B.ncdf((hi - trueDiff) / se);
  };
  B.classicalN = function (base, mde, alpha, power, vr) {
    var v = 2 * base * (1 - base) * (1 - vr), z = B.nppf(1 - alpha / 2) + B.nppf(power);
    return Math.ceil(z * z * v / (mde * mde));
  };
  // checks on what is typed, before any calculation
  B.validCounts = function (c, n) {
    return c !== '' && n !== '' && Number.isInteger(+c) && Number.isInteger(+n) && +n >= 1 && +n <= 1e8 && +c >= 0 && +c <= +n;
  };
  B.validPlan = function (base, lift, traffic) { return +base >= 0.1 && +base <= 99 && +lift >= 0.1 && +base * (1 + lift / 100) <= 99.9 && +traffic >= 1; };
  if (typeof module !== 'undefined') { module.exports = B; return; }

  var root = document.getElementById('abx-app');
  if (!root) return;
  var PT = (document.documentElement.lang || '').toLowerCase().indexOf('pt') === 0;
  var T = PT ? {
    tabs: ['Calculadora bayesiana', 'Espiar o teste', 'Planejador', 'Arquivo de testes', 'Quem tratar', 'Retenção e LTV'],
    loading: 'Carregando...', usersA: 'Usuários, controle (A)', convA: 'Conversões, controle', usersB: 'Usuários, variante (B)', convB: 'Conversões, variante',
    rope: 'Menor diferença que importa (pontos percentuais)', pB: 'Chance de B ser melhor', diff: 'Diferença B menos A (95%)', lossA: 'Perda esperada ficando com A', lossB: 'Perda esperada escolhendo B',
    failed: 'Não foi possível carregar os dados. Recarregue a página para tentar de novo.',
    badCounts: 'Confira os campos: números inteiros, usuários de 1 a 100 milhões e conversões de 0 até o número de usuários do braço.',
    badPlan: 'Confira os campos: conversão de 0,1% a 99%, lift de pelo menos 0,1% (sem passar de 99,9% de conversão na variante) e pelo menos 1 usuário por dia.',
    srm: 'Divisão dos braços (fator de Bayes)', srmOk: 'divisão ok', srmBad: 'divisão suspeita', pts: 'p.p.', post: 'Distribuição a posteriori da taxa de conversão', rate: 'Taxa de conversão',
    shr: 'Com o prior do arquivo de testes (lift relativo)', raw: 'lift observado', shrunk: 'lift encolhido', pPos: 'chance de lift positivo',
    dec: {'B better': 'Lance a variante: todo o intervalo está acima da menor diferença que importa.', 'A better': 'Fique com o controle: todo o intervalo está abaixo da menor diferença que importa.',
      'equivalent': 'Equivalentes na prática: todo o intervalo cabe na faixa que não importa. Decida por custo ou simplicidade.', 'undecided': 'Ainda sem decisão: o intervalo cruza a menor diferença que importa. Siga com o teste como planejado.'},
    calcNote: 'Prior Beta(1, 1) em cada braço. P(B > A) e as perdas esperadas são contas exatas (somas de funções Beta), sem amostragem; o intervalo usa a aproximação normal da diferença. As mesmas funções rodam em Python e dão os mesmos números, conferidos no CI.',
    eff: 'Efeito real (pontos percentuais sobre 10%)', looks: 'Quantas vezes o teste é olhado', declared: 'Testes que declaram um vencedor',
    rules: {fixed_end: 'Teste fixo, lido só no fim', fixed_peek: 'Teste fixo, para no primeiro p < 0,05', msprt: 'mSPRT (sempre válido)', bayes_peek: 'Bayesiano, para no primeiro P(B>A) > 97,5%'},
    peekNote0: 'Sem efeito real, todo vencedor é falso. Olhar 20 vezes e parar no primeiro p < 0,05 declara um vencedor em 24% dos testes, não em 5%; a regra bayesiana equivalente erra o mesmo tanto. Só o mSPRT segura o erro, ao custo de menos poder. Bayesiano não resolve a espiada: o que resolve é uma regra de parada combinada antes.',
    peekNote: 'Com efeito real, "declarar um vencedor" é acertar. O mSPRT paga pela validade em qualquer momento com menos poder neste tamanho de teste.',
    base: 'Conversão do controle (%)', mde: 'Menor lift que importa (% relativo)', traffic: 'Usuários por braço por dia', cuped: 'Redução de variância com covariável pré-teste (CUPED, %)',
    days80: 'Dias para poder clássico de 80%', usersArm: 'usuários por braço', assT: 'Chance de terminar com P(lift > 0) > 95%, se o lift real for o mínimo que importa', days: 'Dias de teste',
    flat: 'Prior plano', arch: 'Prior do arquivo de testes', planNote: 'Com o prior do arquivo, um teste precisa de mais evidência para declarar vitória, porque a maioria dos efeitos reais é pequena. É o que segura a maldição do vencedor. O prior vem de testes de manchete (taxa de clique); para o seu produto, o prior se aprende do seu próprio arquivo de testes.',
    obs: 'Lift observado (log-odds)', shrAx: 'Lift encolhido pelo prior', scT: 'Cada ponto é um teste do holdout: o observado contra o encolhido',
    smHead: ['Erro-padrão', 'Impressões (mediana)', 'Testes significativos', 'Sinal errado (tipo S)', 'Exagero (tipo M)'],
    manyHead: ['Regra', 'Testes "vencedores"'], manyRows: ['p < 0,05 em cada teste', 'Benjamini-Hochberg (FDR 5%)', 'Bayesiano com prior do arquivo, P > 97,5%'],
    archNote: 'Entre os vencedores com p < 0,05 do holdout, o lift observado médio é {r} em log-odds e o encolhido {s}: o vencedor típico exagera cerca de {x} vezes.',
    data: 'Base', sets: {simulator: 'Simulador de assinatura (verdade conhecida)', hillstrom: 'Hillstrom: e-mail e visita', criteo: 'Criteo: anúncio e visita (amostra de 1 milhão)'},
    lnames: {s: 'S-learner', t: 'T-learner', x: 'X-learner', dr: 'DR-learner', r: 'R-learner', grf: 'Causal forest (grf, R)'},
    share: 'Parcela tratada, em ordem de efeito previsto', incr: 'Ganho por 1.000 usuários da base', qiniT: 'Curva Qini: ganho incremental ao tratar os de maior efeito previsto',
    gatesT: 'Efeito médio por quintil do efeito previsto (melhor método), com intervalo de 95%', quint: 'Quintil', budget: 'Orçamento: parcela tratada',
    lHead: ['Método', 'AUUC', 'BLP: heterogeneidade (b2)', 'p de b2', 'Erro do efeito (PEHE)', 'Ganho por 1.000 usuários'],
    arm: {control: 'Controle', treatment: 'Variante'}, exp: 'Experimento', exps: {coach: 'Onboarding com coach', discount: 'Desconto no primeiro mês'},
    survT: 'Assinantes ainda pagando, por mês', month: 'Mês', ltvT: 'LTV em 36 meses por assinante (sBG, 95%)', revT: 'Receita em 12 meses por usuário que entrou',
    surT: 'O experimento lido em 2 semanas pelo surrogate index, contra a verdade em 6 meses', surHead: ['Experimento', 'Conversão (curto prazo)', 'Índice substituto', 'Verdade em 6 meses'],
    growthT: 'Growth accounting mensal de assinantes (SQL)', gNew: 'Novos', gRet: 'Retidos', gChurn: 'Perdidos', qr: 'Quick ratio',
    retNote: 'Dados de assinatura simulados, para que a verdade seja conhecida. O desconto aumenta a conversão mas atrai quem cancela logo: a receita por usuário cai e o índice de duas semanas promete retenção que não vem.'
  } : {
    tabs: ['Bayesian calculator', 'Peeking', 'Planner', 'Test archive', 'Who to treat', 'Retention and LTV'],
    loading: 'Loading...', usersA: 'Users, control (A)', convA: 'Conversions, control', usersB: 'Users, variant (B)', convB: 'Conversions, variant',
    rope: 'Smallest difference that matters (percentage points)', pB: 'Chance that B is better', diff: 'Difference B minus A (95%)', lossA: 'Expected loss keeping A', lossB: 'Expected loss choosing B',
    failed: 'The data could not be loaded. Reload the page to try again.',
    badCounts: 'Check the fields: whole numbers, users from 1 to 100 million and conversions from 0 to the number of users in the arm.',
    badPlan: 'Check the fields: conversion from 0.1% to 99%, a lift of at least 0.1% (without passing 99.9% conversion in the variant) and at least 1 user per day.',
    srm: 'Split between arms (Bayes factor)', srmOk: 'split looks fine', srmBad: 'split is suspect', pts: 'pts', post: 'Posterior distribution of the conversion rate', rate: 'Conversion rate',
    shr: 'With the prior from the test archive (relative lift)', raw: 'observed lift', shrunk: 'shrunk lift', pPos: 'chance the lift is positive',
    dec: {'B better': 'Ship the variant: the whole interval is above the smallest difference that matters.', 'A better': 'Keep control: the whole interval is below the smallest difference that matters.',
      'equivalent': 'Equivalent in practice: the whole interval sits inside the band that does not matter. Decide on cost or simplicity.', 'undecided': 'Not decided yet: the interval crosses the smallest difference that matters. Keep the test running as planned.'},
    calcNote: 'Beta(1, 1) prior on each arm. P(B > A) and the expected losses are exact (sums of Beta functions), with no sampling; the interval uses the normal approximation of the difference. The same functions run in Python and give the same numbers, checked in CI.',
    eff: 'True effect (percentage points over 10%)', looks: 'How many times the test is looked at', declared: 'Tests that declare a winner',
    rules: {fixed_end: 'Fixed test, read once at the end', fixed_peek: 'Fixed test, stop at the first p < 0.05', msprt: 'mSPRT (always valid)', bayes_peek: 'Bayesian, stop at the first P(B>A) > 97.5%'},
    peekNote0: 'With no real effect, every winner is false. Looking 20 times and stopping at the first p < 0.05 declares a winner in 24% of tests, not 5%; the equivalent Bayesian rule errs just as much. Only mSPRT holds the error, at the cost of less power. Bayesian does not fix peeking: a stopping rule agreed in advance does.',
    peekNote: 'With a real effect, "declaring a winner" is getting it right. mSPRT pays for being valid at any time with less power at this test size.',
    base: 'Control conversion (%)', mde: 'Smallest lift that matters (% relative)', traffic: 'Users per arm per day', cuped: 'Variance reduction from a pre-test covariate (CUPED, %)',
    days80: 'Days for 80% classical power', usersArm: 'users per arm', assT: 'Chance of ending with P(lift > 0) > 95%, if the true lift is the smallest that matters', days: 'Days of testing',
    flat: 'Flat prior', arch: 'Test-archive prior', planNote: 'With the archive prior a test needs more evidence to declare a win, because most real effects are small. That is what holds back the winner\'s curse. The prior comes from headline tests (click rates); for your product it is learned from your own archive of tests.',
    obs: 'Observed lift (log-odds)', shrAx: 'Lift shrunk by the prior', scT: 'Each point is a holdout test: observed against shrunk',
    smHead: ['Standard error', 'Impressions (median)', 'Significant tests', 'Wrong sign (type S)', 'Exaggeration (type M)'],
    manyHead: ['Rule', '"Winning" tests'], manyRows: ['p < 0.05 in each test', 'Benjamini-Hochberg (5% FDR)', 'Bayesian with the archive prior, P > 97.5%'],
    archNote: 'Among the holdout winners with p < 0.05, the mean observed lift is {r} in log-odds and the shrunk one {s}: the typical winner exaggerates about {x} times.',
    data: 'Data', sets: {simulator: 'Subscription simulator (known truth)', hillstrom: 'Hillstrom: e-mail and visits', criteo: 'Criteo: ad and visits (1 million sample)'},
    lnames: {s: 'S-learner', t: 'T-learner', x: 'X-learner', dr: 'DR-learner', r: 'R-learner', grf: 'Causal forest (grf, R)'},
    share: 'Share treated, in order of predicted effect', incr: 'Gain per 1,000 users of the base', qiniT: 'Qini curve: incremental gain from treating the highest predicted effects first',
    gatesT: 'Average effect by quintile of predicted effect (best method), with 95% interval', quint: 'Quintile', budget: 'Budget: share treated',
    lHead: ['Method', 'AUUC', 'BLP: heterogeneity (b2)', 'p of b2', 'Effect error (PEHE)', 'Gain per 1,000 users'],
    arm: {control: 'Control', treatment: 'Variant'}, exp: 'Experiment', exps: {coach: 'Onboarding with a coach', discount: 'First-month discount'},
    survT: 'Subscribers still paying, by month', month: 'Month', ltvT: '36-month LTV per subscriber (sBG, 95%)', revT: '12-month revenue per user who signed up',
    surT: 'The experiment read at 2 weeks with the surrogate index, against the 6-month truth', surHead: ['Experiment', 'Conversion (short term)', 'Surrogate index', 'Truth at 6 months'],
    growthT: 'Monthly growth accounting of subscribers (SQL)', gNew: 'New', gRet: 'Retained', gChurn: 'Churned', qr: 'Quick ratio',
    retNote: 'Subscription data is simulated so that the truth is known. The discount lifts conversion but attracts users who cancel early: revenue per user falls and the two-week index promises retention that never comes.'
  };
  var C = {main: '#0f766e', alt: '#c2410c', grey: '#64748b', blue: '#0369a1', red: '#b91c1c', gold: '#a16207'};
  var PAL = [C.main, C.alt, C.blue, C.gold, C.grey, C.red];
  function fmt(x, d) { return Number(x).toLocaleString(PT ? 'pt-BR' : 'en-US', {minimumFractionDigits: d || 0, maximumFractionDigits: d || 0}); }
  function pct(x, d) { return fmt(100 * x, d == null ? 1 : d) + '%'; }
  function el(tag, attrs, html) { var e = document.createElement(tag); for (var k in (attrs || {})) e.setAttribute(k, attrs[k]); if (html != null) e.innerHTML = html; return e; }
  function control(parent, label, input, out) { var w = el('label', {class: 'abx-ctl'}); w.appendChild(el('span', {}, label)); w.appendChild(input); if (out) w.appendChild(out); parent.appendChild(w); return input; }
  function num(v, min, step) { return el('input', {type: 'number', value: v, min: min == null ? 0 : min, step: step || 1}); }
  function range(min, max, step, v) { return el('input', {type: 'range', min: min, max: max, step: step, value: v}); }
  function select(opts, val) { var s = el('select'); opts.forEach(function (o) { var op = el('option', {value: o[0]}, o[1]); if (String(o[0]) === String(val)) op.selected = true; s.appendChild(op); }); return s; }
  function card(parent, label) { var c = el('div', {class: 'abx-card'}); c.appendChild(el('div', {class: 'abx-card-l'}, label)); var v = el('div', {class: 'abx-card-v'}); c.appendChild(v); var s = el('div', {class: 'abx-card-s'}); c.appendChild(s); parent.appendChild(c); return {v: v, s: s}; }
  function box(p, cls) { var b = el('div', {class: 'abx-chart ' + (cls || '')}); var cv = el('canvas'); b.appendChild(cv); p.appendChild(b); return cv; }
  function table(p, head, rows) {
    var t = el('table', {class: 'abx-table'}), th = el('thead'), tr = el('tr');
    head.forEach(function (h) { tr.appendChild(el('th', {}, h)); }); th.appendChild(tr); t.appendChild(th);
    var tb = el('tbody'); rows.forEach(function (r) { var x = el('tr'); r.forEach(function (c) { x.appendChild(el('td', {}, c)); }); tb.appendChild(x); }); t.appendChild(tb);
    p.appendChild(t); return t;
  }
  var tc = function () { return getComputedStyle(root).color; };
  function opts(yfmt, xTitle, yTitle) {
    var c = tc();
    return {locale: PT ? 'pt-BR' : 'en-US', responsive: true, maintainAspectRatio: false, animation: false, interaction: {mode: 'index', intersect: false},
      plugins: {legend: {labels: {color: c, boxWidth: 14, filter: function (i) { return i.text; }}}},
      scales: {x: {title: {display: !!xTitle, text: xTitle, color: c}, ticks: {color: c, maxTicksLimit: 10, maxRotation: 0}, grid: {display: false}},
        y: {title: {display: !!yTitle, text: yTitle, color: c}, ticks: yfmt ? {color: c, callback: yfmt} : {color: c}, grid: {color: 'rgba(127,127,127,.15)'}}}};
  }

  root.appendChild(el('p', {}, T.loading));
  fetch(root.getAttribute('data-src')).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then(build, function () { root.innerHTML = '<p class="abx-dec">' + T.failed + '</p>'; });

  function build(D) {
    root.innerHTML = '';
    var nav = el('div', {class: 'abx-tabs'}); root.appendChild(nav);
    var made = {}, makers = [calc, peek, plan, arch, who, ret];
    var panes = T.tabs.map(function (t, i) { var b = el('button', {type: 'button'}, t); nav.appendChild(b); var p = el('div', {class: 'abx-pane'}); root.appendChild(p); b.addEventListener('click', function () { show(i); }); return {b: b, p: p}; });
    function show(i) { panes.forEach(function (x, j) { x.p.style.display = i === j ? 'block' : 'none'; x.b.classList.toggle('on', i === j); }); if (!made[i]) { made[i] = 1; makers[i](panes[i].p, D); } }
    show(0);
  }

  // ---- 1. calculator ---------------------------------------------------------------------------
  function calc(p, D) {
    var ex = D.bayes.example, pr = D.archive.prior;
    var ctl = el('div', {class: 'abx-ctls'}); p.appendChild(ctl);
    var nA = control(ctl, T.usersA, num(ex.na, 1)), cA = control(ctl, T.convA, num(ex.ca)), nB = control(ctl, T.usersB, num(ex.nb, 1)), cB = control(ctl, T.convB, num(ex.cb));
    var rO = el('output'), rp = control(ctl, T.rope, range(0, 3, 0.1, 0.5), rO);
    var cards = el('div', {class: 'abx-cards'}); p.appendChild(cards);
    var kP = card(cards, T.pB), kD = card(cards, T.diff), kA = card(cards, T.lossA), kB = card(cards, T.lossB), kS = card(cards, T.srm);
    var dec = el('p', {class: 'abx-dec'}); p.appendChild(dec);
    p.appendChild(el('h4', {}, T.post));
    var ch = new Chart(box(p, 'abx-chart-s'), {type: 'line', data: {labels: [], datasets: [
      {label: 'A', data: [], borderColor: C.grey, backgroundColor: 'rgba(100,116,139,.15)', fill: true, borderWidth: 2, pointRadius: 0},
      {label: 'B', data: [], borderColor: C.main, backgroundColor: 'rgba(15,118,110,.15)', fill: true, borderWidth: 2, pointRadius: 0}]},
      options: opts(null, T.rate)});
    ch.options.scales.y.ticks.display = false;
    p.appendChild(el('h4', {}, T.shr));
    var cards2 = el('div', {class: 'abx-cards'}); p.appendChild(cards2);
    var kR = card(cards2, T.raw), kH = card(cards2, T.shrunk), kQ = card(cards2, T.pPos);
    p.appendChild(el('p', {class: 'abx-note'}, T.calcNote));
    function dens(c, n, x) { var a = 1 + c, b = 1 + n - c; return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - B.lbeta(a, b)); }
    function update() {
      var rope = +rp.value / 100; rO.textContent = fmt(+rp.value, 1) + ' ' + T.pts;
      if (!B.validCounts(cA.value, nA.value) || !B.validCounts(cB.value, nB.value)) {
        [kP, kD, kA, kB, kS, kR, kH, kQ].forEach(function (k) { k.v.textContent = 'n/a'; k.s.textContent = ''; });
        dec.textContent = T.badCounts; ch.data.labels = []; ch.data.datasets.forEach(function (d) { d.data = []; }); ch.update();
        return;
      }
      var na = +nA.value, ca = +cA.value, nb = +nB.value, cb = +cB.value;
      var pb = B.probBBeatsA(ca, na, cb, nb), L = B.expectedLoss(ca, na, cb, nb), R = B.rope(ca, na, cb, nb, rope), bf = B.srm(na, nb);
      kP.v.textContent = pct(pb); kP.s.textContent = '';
      kD.v.textContent = fmt(100 * R.diff, 2) + ' ' + T.pts; kD.s.textContent = fmt(100 * R.lo, 2) + ' ' + (PT ? 'a' : 'to') + ' ' + fmt(100 * R.hi, 2);
      kA.v.textContent = fmt(Math.max(0, 100 * L[0]), 3) + ' ' + T.pts; kB.v.textContent = fmt(Math.max(0, 100 * L[1]), 3) + ' ' + T.pts;
      kS.v.textContent = bf < 0.01 ? '< 0,01'.replace(',', PT ? ',' : '.') : bf > 1000 ? '> ' + fmt(1000) : fmt(bf, 2); kS.s.textContent = bf > 10 ? T.srmBad : T.srmOk;
      dec.textContent = T.dec[R.decision];
      var ra = (ca + 1) / (na + 2), rb = (cb + 1) / (nb + 2), sd = Math.max(Math.sqrt(ra * (1 - ra) / na), Math.sqrt(rb * (1 - rb) / nb));
      var lo = Math.max(1e-6, Math.min(ra, rb) - 5 * sd), hi = Math.min(1 - 1e-6, Math.max(ra, rb) + 5 * sd), xs = [];
      for (var i = 0; i <= 120; i++) xs.push(lo + (hi - lo) * i / 120);
      ch.data.labels = xs.map(function (x) { return pct(x, 2); });
      ch.data.datasets[0].data = xs.map(function (x) { return dens(ca, na, x); });
      ch.data.datasets[1].data = xs.map(function (x) { return dens(cb, nb, x); });
      ch.update();
      var la = Math.log((ca + 0.5) / (na - ca + 0.5)), lb = Math.log((cb + 0.5) / (nb - cb + 0.5)), est = lb - la;
      var se = Math.sqrt(1 / (ca + 0.5) + 1 / (na - ca + 0.5) + 1 / (cb + 0.5) + 1 / (nb - cb + 0.5));
      var sh = B.mixturePosteriorMean(est, se, pr);
      kR.v.textContent = pct(Math.exp(est) - 1); kH.v.textContent = pct(Math.exp(sh) - 1); kQ.v.textContent = pct(B.mixtureProbPositive(est, se, pr));
    }
    [nA, cA, nB, cB].forEach(function (x) { x.addEventListener('input', update); }); rp.addEventListener('input', update);
    update();
  }

  // ---- 2. peeking ------------------------------------------------------------------------------
  function peek(p, D) {
    var P = D.bayes.peeking;
    var ctl = el('div', {class: 'abx-ctls'}); p.appendChild(ctl);
    var sE = control(ctl, T.eff, select([[0, '0'], [0.005, '0,5'.replace(',', PT ? ',' : '.')], [0.01, '1']], 0));
    p.appendChild(el('h4', {}, T.declared));
    var keys = ['fixed_end', 'fixed_peek', 'bayes_peek', 'msprt'], looks = [1, 5, 10, 20];
    var ch = new Chart(box(p, 'abx-chart-s'), {type: 'bar', data: {labels: looks.map(String), datasets: keys.map(function (k, i) {
      return {label: T.rules[k], data: [], backgroundColor: [C.grey, C.red, C.gold, C.main][i], borderRadius: 4}; })}, options: opts(function (v) { return pct(v, 0); }, T.looks)});
    var note = el('p', {class: 'abx-note'}); p.appendChild(note);
    function update() {
      var e = +sE.value;
      keys.forEach(function (k, i) { ch.data.datasets[i].data = looks.map(function (l) { var r = P.filter(function (x) { return x.effect === e && x.looks === l; })[0]; return r[k]; }); });
      ch.update(); note.textContent = e === 0 ? T.peekNote0 : T.peekNote;
    }
    sE.addEventListener('change', update); update();
  }

  // ---- 3. planner ------------------------------------------------------------------------------
  function plan(p, D) {
    var pr = D.archive.prior;
    var ctl = el('div', {class: 'abx-ctls'}); p.appendChild(ctl);
    var sB = control(ctl, T.base, num(30, 0.1, 0.1)), sM = control(ctl, T.mde, num(5, 0.1, 0.1)), sT = control(ctl, T.traffic, num(1000, 1, 50));
    var cO = el('output'), sC = control(ctl, T.cuped, range(0, 60, 5, 0), cO);
    var cards = el('div', {class: 'abx-cards'}); p.appendChild(cards);
    var kN = card(cards, T.days80);
    var msg = el('p', {class: 'abx-dec'}, T.badPlan); p.appendChild(msg);
    p.appendChild(el('h4', {}, T.assT));
    var ch = new Chart(box(p, 'abx-chart-s'), {type: 'line', data: {labels: [], datasets: [
      {label: T.flat, data: [], borderColor: C.grey, borderWidth: 2, pointRadius: 0}, {label: T.arch, data: [], borderColor: C.main, borderWidth: 2, pointRadius: 0}]},
      options: opts(function (v) { return pct(v, 0); }, T.days)});
    ch.options.scales.y.min = 0; ch.options.scales.y.max = 1;
    p.appendChild(el('p', {class: 'abx-note'}, T.planNote));
    function update() {
      cO.textContent = sC.value + '%';
      var ok = B.validPlan(sB.value, sM.value, sT.value);
      msg.style.display = ok ? 'none' : '';
      if (!ok) { kN.v.textContent = 'n/a'; kN.s.textContent = ''; ch.data.labels = []; ch.data.datasets.forEach(function (d) { d.data = []; }); ch.update(); return; }
      var base = +sB.value / 100, rel = +sM.value / 100, traffic = +sT.value, vr = +sC.value / 100;
      var p1 = base * (1 + rel), mde = p1 - base;
      var n = B.classicalN(base, mde, 0.05, 0.8, vr), days = Math.ceil(n / traffic);
      kN.v.textContent = fmt(days); kN.s.textContent = fmt(n) + ' ' + T.usersArm;
      var dLog = Math.log(p1 / (1 - p1)) - Math.log(base / (1 - base)), maxD = Math.max(14, Math.min(365, Math.ceil(days * 2.5))), xs = [], a1 = [], a2 = [];
      for (var d = 1; d <= maxD; d += Math.max(1, Math.round(maxD / 60))) {
        var nn = d * traffic, se = Math.sqrt(2 * (1 - vr) / (nn * base * (1 - base)));
        xs.push(d); a1.push(B.assuranceFlat(dLog, se, 0.95)); a2.push(B.assuranceMixture(dLog, se, pr, 0.95));
      }
      ch.data.labels = xs; ch.data.datasets[0].data = a1; ch.data.datasets[1].data = a2; ch.update();
    }
    [sB, sM, sT].forEach(function (x) { x.addEventListener('input', update); }); sC.addEventListener('input', update); update();
  }

  // ---- 4. test archive -------------------------------------------------------------------------
  function arch(p, D) {
    var A = D.archive, S = A.scatter;
    p.appendChild(el('h4', {}, T.scT));
    var pts = S.est.map(function (e, i) { return {x: e, y: S.post[i]}; });
    var ch = new Chart(box(p, 'abx-chart-s'), {type: 'scatter', data: {datasets: [
      {label: '', data: pts, backgroundColor: 'rgba(15,118,110,.35)', pointRadius: 2},
      {label: '', data: [{x: -1.5, y: -1.5}, {x: 1.5, y: 1.5}], type: 'line', borderColor: C.grey, borderDash: [4, 4], borderWidth: 1, pointRadius: 0}]},
      options: opts(null, T.obs, T.shrAx)});
    ch.options.interaction = {mode: 'nearest', intersect: true}; ch.options.plugins.legend.display = false;
    ch.options.scales.x.min = -1.5; ch.options.scales.x.max = 1.5; ch.options.scales.y.min = -1.5; ch.options.scales.y.max = 1.5; ch.update();
    var W = A.winners;
    p.appendChild(el('p', {class: 'abx-note'}, T.archNote.replace('{r}', fmt(W.raw_abs, 2)).replace('{s}', fmt(W.shrunk_abs, 2)).replace('{x}', fmt(W.raw_abs / W.shrunk_abs, 1))));
    table(p, T.smHead, A.type_sm.map(function (r) { return [fmt(r.se, 2), fmt(r.n_median), pct(r.significant, 0), pct(r.type_s, 1), fmt(r.type_m, 2) + 'x']; }));
    var M = A.many;
    table(p, T.manyHead, [[T.manyRows[0], fmt(M.p05) + ' / ' + fmt(M.tests)], [T.manyRows[1], fmt(M.bh)], [T.manyRows[2], fmt(M.bayes_975)]]);
  }

  // ---- 5. who to treat -------------------------------------------------------------------------
  function who(p, D) {
    var CA = D.causal;
    var ctl = el('div', {class: 'abx-ctls'}); p.appendChild(ctl);
    var sD = control(ctl, T.data, select(['simulator', 'hillstrom', 'criteo'].map(function (k) { return [k, T.sets[k]]; }), 'hillstrom'));
    var bO = el('output'), sBu = control(ctl, T.budget, select([[0, '10%'], [1, '25%'], [2, '50%']], 0));
    p.appendChild(el('h4', {}, T.qiniT));
    var ch = new Chart(box(p, 'abx-chart-s'), {type: 'line', data: {labels: [], datasets: []}, options: opts(function (v) { return fmt(1000 * v, 0); }, T.share, T.incr)});
    var tw = el('div'); p.appendChild(tw);
    p.appendChild(el('h4', {}, T.gatesT));
    var gch = new Chart(box(p, 'abx-chart-s'), {type: 'bar', data: {labels: [1, 2, 3, 4, 5], datasets: [{label: '', data: [], backgroundColor: C.main, borderRadius: 4},
      {label: '', type: 'line', data: [], borderColor: C.grey, showLine: false, pointStyle: 'line', pointRadius: 10, borderWidth: 2},
      {label: '', type: 'line', data: [], borderColor: C.grey, showLine: false, pointStyle: 'line', pointRadius: 10, borderWidth: 2}]},
      options: opts(function (v) { return fmt(100 * v, 1) + ' ' + T.pts; }, T.quint)});
    gch.options.plugins.legend.display = false;
    function update() {
      var R = CA[sD.value], ks = Object.keys(R.learners), bi = +sBu.value;
      ch.data.labels = R.learners[ks[0]].curve.map(function (c) { return pct(c[0], 0); });
      ch.data.datasets = ks.map(function (k, i) { return {label: T.lnames[k], data: R.learners[k].curve.map(function (c) { return c[1]; }), borderColor: PAL[i % PAL.length], borderWidth: k === R.best ? 3 : 1.5, pointRadius: 0}; });
      var last = R.learners[ks[0]].curve; ch.data.datasets.push({label: PT ? 'Ao acaso' : 'Random', data: last.map(function (c) { return c[0] * last[last.length - 1][1]; }), borderColor: C.grey, borderDash: [4, 4], borderWidth: 1, pointRadius: 0});
      ch.update();
      tw.innerHTML = '';
      table(tw, T.lHead, ks.map(function (k) { var L = R.learners[k]; return [T.lnames[k] + (k === R.best ? ' *' : ''), fmt(1000 * L.auuc, 2), fmt(L.blp.beta2, 2), L.blp.p_beta2 < 0.001 ? '< 0,001'.replace(',', PT ? ',' : '.') : fmt(L.blp.p_beta2, 3), L.pehe == null ? '' : fmt(100 * L.pehe, 2) + ' ' + T.pts, fmt(1000 * L.policy[bi].gain_per_user, 1)]; }));
      gch.data.datasets[0].data = R.gates.map(function (g) { return g.ate; });
      gch.data.datasets[1].data = R.gates.map(function (g) { return g.lo; }); gch.data.datasets[2].data = R.gates.map(function (g) { return g.hi; });
      gch.update();
    }
    sD.addEventListener('change', update); sBu.addEventListener('change', update); update();
  }

  // ---- 6. retention ----------------------------------------------------------------------------
  function ret(p, D) {
    var RT = D.retention;
    var ctl = el('div', {class: 'abx-ctls'}); p.appendChild(ctl);
    var sX = control(ctl, T.exp, select([['coach', T.exps.coach], ['discount', T.exps.discount]], 'coach'));
    var cards = el('div', {class: 'abx-cards'}); p.appendChild(cards);
    var kc = card(cards, T.ltvT + ': ' + T.arm.control), kt = card(cards, T.ltvT + ': ' + T.arm.treatment), kr = card(cards, T.revT);
    p.appendChild(el('h4', {}, T.survT));
    var months = []; for (var m = 0; m <= 12; m++) months.push(m);
    var ch = new Chart(box(p, 'abx-chart-s'), {type: 'line', data: {labels: months, datasets: [
      {label: T.arm.control, data: [], borderColor: C.grey, borderWidth: 2, pointRadius: 2}, {label: T.arm.treatment, data: [], borderColor: C.main, borderWidth: 2, pointRadius: 2}]},
      options: opts(function (v) { return pct(v, 0); }, T.month)});
    ch.options.scales.y.min = 0;
    function update() {
      var E = RT[sX.value].arms, c = E.control, t = E.treatment;
      kc.v.textContent = 'US$ ' + fmt(c.ltv.ltv36); kc.s.textContent = fmt(c.ltv.lo) + ' – ' + fmt(c.ltv.hi);
      kt.v.textContent = 'US$ ' + fmt(t.ltv.ltv36); kt.s.textContent = fmt(t.ltv.lo) + ' – ' + fmt(t.ltv.hi);
      kr.v.textContent = 'US$ ' + fmt(t.revenue_per_user_12m, 2) + ' / ' + fmt(c.revenue_per_user_12m, 2); kr.s.textContent = T.arm.treatment + ' / ' + T.arm.control;
      ch.data.datasets[0].data = c.survival; ch.data.datasets[1].data = t.survival; ch.update();
    }
    sX.addEventListener('change', update); update();
    p.appendChild(el('h4', {}, T.surT));
    table(p, T.surHead, ['coach', 'discount'].map(function (k) { var s = RT[k].surrogate; return [T.exps[k], '+' + fmt(100 * s.short_effect, 1) + ' ' + T.pts, (s.index_effect >= 0 ? '+' : '') + fmt(100 * s.index_effect, 1) + ' ' + T.pts, (s.true_effect >= 0 ? '+' : '') + fmt(100 * s.true_effect, 1) + ' ' + T.pts]; }));
    p.appendChild(el('p', {class: 'abx-note'}, T.retNote));
    var G = RT.growth;
    p.appendChild(el('h4', {}, T.growthT));
    new Chart(box(p, 'abx-chart-s'), {type: 'bar', data: {labels: G.month, datasets: [
      {label: T.gRet, data: G.retained, backgroundColor: 'rgba(15,118,110,.55)', stack: 's'}, {label: T.gNew, data: G.new, backgroundColor: C.main, stack: 's'},
      {label: T.gChurn, data: G.churned.map(function (v) { return -v; }), backgroundColor: C.alt, stack: 's'}]},
      options: (function () { var o = opts(function (v) { return fmt(Math.abs(v)); }, T.month); o.scales.x.stacked = true; o.scales.y.stacked = true; return o; })()});
  }
})();
