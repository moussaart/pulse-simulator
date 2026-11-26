/* PULSE Simulator Documentation · interactions */
(function () {
    'use strict';

    var scriptEl = document.currentScript;
    var base = scriptEl ? scriptEl.getAttribute('src').replace(/script\.js(\?.*)?$/, '') : '';
    var root = document.documentElement;
    var body = document.body;

    /* ---------- Centralized download & paper links (config.js) ---------- */
    var cfg = document.createElement('script');
    cfg.src = base + 'config.js';
    cfg.onload = function () {
        if (typeof PULSE_CONFIG === 'undefined') return;
        if (PULSE_CONFIG.downloadUrl) {
            document.querySelectorAll('.pulse-download-link').forEach(function (a) {
                a.href = PULSE_CONFIG.downloadUrl;
            });
        }
        if (PULSE_CONFIG.paperUrl) {
            document.querySelectorAll('.pulse-paper-link').forEach(function (a) {
                a.href = PULSE_CONFIG.paperUrl;
                a.setAttribute('target', '_blank');
                a.setAttribute('rel', 'noopener');
            });
            document.querySelectorAll('.pulse-paper-external').forEach(function (a) {
                a.href = PULSE_CONFIG.paperUrl;
                a.hidden = false;
            });
        }
    };
    document.head.appendChild(cfg);

    /* ---------- Theme ---------- */
    var archImg = document.getElementById('architecture-diagram');

    function isDark() { return root.getAttribute('data-theme') === 'dark'; }

    function syncTheme() {
        var dark = isDark();
        document.querySelectorAll('.theme-toggle').forEach(function (b) {
            b.setAttribute('aria-pressed', String(dark));
            b.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
        });
        if (archImg) {
            archImg.src = base + (dark ? 'assets/architecture_black_bg.svg' : 'assets/architecture_white_bg.svg');
        }
    }

    document.querySelectorAll('.theme-toggle').forEach(function (b) {
        b.addEventListener('click', function () {
            var next = isDark() ? 'light' : 'dark';
            root.setAttribute('data-theme', next);
            try { localStorage.setItem('theme', next); } catch (e) { /* storage unavailable */ }
            syncTheme();
        });
    });
    syncTheme();

    /* ---------- Mobile navigation drawer ---------- */
    var toggle = document.querySelector('.nav-toggle');
    var sidebar = document.getElementById('sidebar');

    function setNav(open) {
        body.classList.toggle('nav-open', open);
        if (toggle) {
            toggle.setAttribute('aria-expanded', String(open));
            toggle.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation');
        }
    }

    if (toggle) {
        toggle.addEventListener('click', function () { setNav(!body.classList.contains('nav-open')); });
    }
    document.querySelectorAll('[data-nav-close]').forEach(function (el) {
        el.addEventListener('click', function () { setNav(false); });
    });
    document.addEventListener('keydown', function (e) {
        if (e.key === 'Escape' && body.classList.contains('nav-open')) {
            setNav(false);
            if (toggle) toggle.focus();
        }
    });
    if (sidebar) {
        sidebar.querySelectorAll('a').forEach(function (a) {
            a.addEventListener('click', function () { setNav(false); });
        });
    }
    var desktopMq = window.matchMedia('(min-width: 961px)');
    var onMq = function (e) { if (e.matches) setNav(false); };
    if (desktopMq.addEventListener) desktopMq.addEventListener('change', onMq);
    else if (desktopMq.addListener) desktopMq.addListener(onMq);

    /* ---------- Tables: horizontal scroll wrapper ---------- */
    document.querySelectorAll('.doc table').forEach(function (t) {
        if (t.parentElement.classList.contains('table-scroll')) return;
        var w = document.createElement('div');
        w.className = 'table-scroll';
        t.parentNode.insertBefore(w, t);
        w.appendChild(t);
    });

    /* ---------- Code blocks: copy button ---------- */
    function copyText(text, done, fail) {
        if (navigator.clipboard && window.isSecureContext) {
            navigator.clipboard.writeText(text).then(done, fail);
            return;
        }
        var ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand('copy') ? done() : fail(); } catch (e) { fail(); }
        document.body.removeChild(ta);
    }

    document.querySelectorAll('.doc pre:not(.mermaid)').forEach(function (pre) {
        var wrap = document.createElement('div');
        wrap.className = 'code-block';
        pre.parentNode.insertBefore(wrap, pre);
        wrap.appendChild(pre);

        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'copy-btn';
        btn.textContent = 'Copy';
        btn.setAttribute('aria-label', 'Copy code to clipboard');
        btn.addEventListener('click', function () {
            copyText(pre.innerText.replace(/\n$/, ''), function () {
                btn.textContent = 'Copied';
                setTimeout(function () { btn.textContent = 'Copy'; }, 1600);
            }, function () {
                btn.textContent = 'Press Ctrl+C';
            });
        });
        wrap.appendChild(btn);
    });

    /* ---------- First-visit intro video modal ---------- */
    var introModal = document.getElementById('intro-video-modal');
    var introVideo = document.getElementById('intro-modal-video');
    var introMuteBtn = document.getElementById('intro-mute-toggle');
    var introReturnFocus = null;
    var INTRO_KEY = 'pulse_intro_seen';

    if (introModal && introVideo) {
        function syncMuteBtn() {
            if (!introMuteBtn) return;
            var muted = introVideo.muted;
            introMuteBtn.textContent = muted ? 'Unmute' : 'Mute';
            introMuteBtn.setAttribute('aria-pressed', String(muted));
        }

        function openIntro(autoMuted, trigger) {
            introReturnFocus = trigger || null;
            document.querySelectorAll('.media-frame video').forEach(function (v) {
                try { v.pause(); } catch (e) {}
            });
            introModal.hidden = false;
            body.classList.add('modal-open');
            introVideo.muted = Boolean(autoMuted);
            syncMuteBtn();
            introVideo.currentTime = 0;
            var p = introVideo.play();
            if (p && typeof p.catch === 'function') p.catch(function () {});
            var closeFocus = introModal.querySelector('.intro-modal-footer [data-intro-close]') || introModal.querySelector('[data-intro-close]');
            if (closeFocus) closeFocus.focus();
        }

        function closeIntro() {
            if (introModal.hidden) return;
            introVideo.pause();
            introModal.hidden = true;
            body.classList.remove('modal-open');
            try { localStorage.setItem(INTRO_KEY, '1'); } catch (e) {}
            document.querySelectorAll('.media-frame video').forEach(function (v) {
                var p = v.play();
                if (p && typeof p.catch === 'function') p.catch(function () {});
            });
            if (introReturnFocus && typeof introReturnFocus.focus === 'function') {
                introReturnFocus.focus();
            }
            introReturnFocus = null;
        }

        introModal.querySelectorAll('[data-intro-close]').forEach(function (el) {
            el.addEventListener('click', closeIntro);
        });

        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape' && !introModal.hidden) {
                closeIntro();
            }
        });

        if (introMuteBtn) {
            introMuteBtn.addEventListener('click', function () {
                introVideo.muted = !introVideo.muted;
                syncMuteBtn();
                if (!introVideo.muted && introVideo.paused) {
                    var p = introVideo.play();
                    if (p && typeof p.catch === 'function') p.catch(function () {});
                }
            });
            introVideo.addEventListener('volumechange', syncMuteBtn);
        }

        document.querySelectorAll('[data-open-intro]').forEach(function (btn) {
            btn.addEventListener('click', function () {
                openIntro(false, btn);
            });
        });

        var introSeen = false;
        try { introSeen = localStorage.getItem(INTRO_KEY) === '1'; } catch (e) {}
        if (!introSeen) {
            openIntro(true, null);
        }
    }

    /* ---------- Headings: ids, anchors, table of contents ---------- */
    var section = document.querySelector('.doc .doc-section');
    var main = document.querySelector('.main');
    var tocAside = document.querySelector('.toc');

    if (!section || body.classList.contains('page-home')) {
        if (main) main.classList.add('no-toc');
        return;
    }

    var heads = Array.prototype.slice.call(section.querySelectorAll(':scope > h2, :scope > h3'));
    var used = {};

    function slugify(text) {
        var s = text.toLowerCase()
            .replace(/\$[^$]*\$/g, '')
            .replace(/^\s*\d+\.\s*/, '')
            .replace(/[^\w\s-]/g, '')
            .trim()
            .replace(/\s+/g, '-')
            .replace(/-+/g, '-') || 'section';
        var unique = s, i = 2;
        while (used[unique]) { unique = s + '-' + i++; }
        used[unique] = true;
        return unique;
    }

    function label(h) {
        var clone = h.cloneNode(true);
        clone.querySelectorAll('.anchor, mjx-container').forEach(function (n) { n.remove(); });
        return clone.textContent
            .replace(/\s*\(\$[^$]*\$\)|\$[^$]*\$/g, '')
            .replace(/\(\s*\)/g, '')
            .trim();
    }

    var items = heads.map(function (h) {
        var text = label(h);
        if (!h.id) h.id = slugify(text);
        else used[h.id] = true;
        var a = document.createElement('a');
        a.className = 'anchor';
        a.href = '#' + h.id;
        a.setAttribute('aria-label', 'Link to section: ' + text);
        a.textContent = '#';
        h.appendChild(a);
        return { id: h.id, text: text, sub: h.tagName === 'H3', el: h };
    });

    if (items.length < 3) {
        if (main) main.classList.add('no-toc');
        return;
    }

    function buildList(list) {
        items.forEach(function (it) {
            var li = document.createElement('li');
            if (it.sub) li.className = 'sub';
            var a = document.createElement('a');
            a.href = '#' + it.id;
            a.textContent = it.text;
            a.setAttribute('data-target', it.id);
            li.appendChild(a);
            list.appendChild(li);
        });
    }

    if (tocAside) {
        buildList(tocAside.querySelector('.toc-list'));
        tocAside.hidden = false;
    }

    var header = section.querySelector('.page-header');
    if (header) {
        var det = document.createElement('details');
        det.className = 'toc-inline';
        var sum = document.createElement('summary');
        sum.textContent = 'On this page';
        var ol = document.createElement('ol');
        buildList(ol);
        det.appendChild(sum);
        det.appendChild(ol);
        header.insertAdjacentElement('afterend', det);
        ol.addEventListener('click', function (e) { if (e.target.tagName === 'A') det.open = false; });
    }

    /* Scroll spy */
    if ('IntersectionObserver' in window && tocAside) {
        var links = tocAside.querySelectorAll('a[data-target]');
        var setActive = function (id) {
            links.forEach(function (l) { l.classList.toggle('active', l.getAttribute('data-target') === id); });
        };
        var io = new IntersectionObserver(function (entries) {
            entries.forEach(function (en) { if (en.isIntersecting) setActive(en.target.id); });
        }, { rootMargin: '-80px 0px -70% 0px', threshold: 0 });
        items.forEach(function (it) { io.observe(it.el); });
    }
})();
