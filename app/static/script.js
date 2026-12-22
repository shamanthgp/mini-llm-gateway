document.addEventListener('DOMContentLoaded', () => {
    const apiKeyInput = document.getElementById('api-key-input');

    // Migrate away from persistent localStorage to tab-scoped sessionStorage
    const legacyKey = localStorage.getItem('gateway_api_key');
    if (legacyKey) {
        if (!sessionStorage.getItem('gateway_api_key')) {
            sessionStorage.setItem('gateway_api_key', legacyKey);
        }
        localStorage.removeItem('gateway_api_key');
    }

    if (sessionStorage.getItem('gateway_api_key')) {
        apiKeyInput.value = sessionStorage.getItem('gateway_api_key');
    }

    function syncApiKey() {
        const val = apiKeyInput.value.trim();
        if (val) {
            sessionStorage.setItem('gateway_api_key', val);
        } else {
            sessionStorage.removeItem('gateway_api_key');
        }
        return val;
    }

    ['input', 'change'].forEach((evt) => {
        apiKeyInput.addEventListener(evt, () => {
            syncApiKey();
            if (!document.getElementById('workers-view').classList.contains('hidden')) fetchWorkers();
            if (!document.getElementById('metrics-view').classList.contains('hidden')) fetchMetrics();
        });
    });

    function esc(value) {
        return String(value).replace(/[&<>"']/g, (c) => (
            { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
        ));
    }

    if (typeof DOMPurify !== 'undefined') {
        DOMPurify.addHook('afterSanitizeAttributes', (node) => {
            if (node.tagName === 'A') {
                node.setAttribute('rel', 'noopener noreferrer');
            }
        });
    }

    function renderMarkdown(text) {
        const rawHtml = typeof marked !== 'undefined' ? marked.parse(text || '') : esc(text || '');
        if (typeof DOMPurify !== 'undefined') {
            return DOMPurify.sanitize(rawHtml, {
                FORBID_TAGS: ['style', 'form', 'input', 'textarea', 'select', 'button', 'iframe', 'object', 'embed'],
                FORBID_ATTR: ['style'],
                ALLOW_DATA_ATTR: false
            });
        }
        return esc(text || '');
    }

    function getHeaders() {
        const headers = { 'Content-Type': 'application/json' };
        const key = apiKeyInput.value.trim() || sessionStorage.getItem('gateway_api_key');
        if (key) {
            headers['Authorization'] = `Bearer ${key}`;
        }
        return headers;
    }

    // Navigation
    const navItems = document.querySelectorAll('.nav-item');
    const views = document.querySelectorAll('.view');

    navItems.forEach(item => {
        item.addEventListener('click', () => {
            navItems.forEach(n => n.classList.remove('active'));
            views.forEach(v => v.classList.add('hidden'));
            
            item.classList.add('active');
            document.getElementById(`${item.dataset.tab}-view`).classList.remove('hidden');
            
            if (item.dataset.tab === 'workers') fetchWorkers();
            if (item.dataset.tab === 'metrics') fetchMetrics();
        });
    });

    // Chat Logic
    const chatForm = document.getElementById('chat-form');
    const chatInput = document.getElementById('chat-input');
    const messagesArea = document.getElementById('chat-messages');
    const clearBtn = document.getElementById('clear-btn');
    const modelSelect = document.getElementById('model-select');
    
    let messages = [];

    function appendMessage(role, content) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${role}`;
        msgDiv.innerHTML = `
            <div class="avatar">${role === 'user' ? 'U' : 'AI'}</div>
            <div class="content">${renderMarkdown(content)}</div>
        `;
        messagesArea.appendChild(msgDiv);
        messagesArea.scrollTop = messagesArea.scrollHeight;
        return msgDiv;
    }

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const text = chatInput.value.trim();
        if (!text) return;

        chatInput.value = '';
        appendMessage('user', text);
        const userMessage = { role: 'user', content: text };
        messages.push(userMessage);

        const aiMsgDiv = appendMessage('assistant', '');
        const contentDiv = aiMsgDiv.querySelector('.content');
        
        document.getElementById('debug-req-id').textContent = 'Routing...';
        document.getElementById('debug-latency').textContent = '...';
        
        try {
            const startTime = Date.now();
            const response = await fetch('/v1/chat/completions', {
                method: 'POST',
                headers: getHeaders(),
                body: JSON.stringify({
                    model: modelSelect.value,
                    messages: messages,
                    max_tokens: 1024,
                    stream: true
                })
            });

            if (!response.ok) throw new Error(`Gateway Error: ${response.status}`);
            
            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let aiText = '';
            let buffer = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                
                buffer += decoder.decode(value, {stream: true});
                const lines = buffer.split('\n');
                
                // Keep the last partial line in the buffer
                buffer = lines.pop();
                
                for (const line of lines) {
                    if (line.trim().startsWith('data: ')) {
                        const dataStr = line.trim().slice(6);
                        if (dataStr === '[DONE]') continue;
                        let data;
                        try {
                            data = JSON.parse(dataStr);
                        } catch (e) {
                            continue;
                        }
                        if (data.error) throw new Error(data.error.message || data.error);
                        if (data.choices && data.choices[0].delta && data.choices[0].delta.content) {
                            aiText += data.choices[0].delta.content;
                            contentDiv.innerHTML = renderMarkdown(aiText);
                            messagesArea.scrollTop = messagesArea.scrollHeight;
                        }

                        document.getElementById('debug-req-id').textContent = `${data.id || '-'}`;
                        document.getElementById('debug-latency').textContent = `${Date.now() - startTime}ms`;
                    }
                }
            }
            if (!aiText) throw new Error('The model returned an empty reply. Please try again.');
            messages.push({ role: 'assistant', content: aiText });
        } catch (error) {
            // Keep unanswered turns out of the history sent with later requests
            messages = messages.filter(m => m !== userMessage);
            contentDiv.innerHTML = `<span class="error-text">${esc(error.message)}</span>`;
            document.getElementById('debug-req-id').textContent = 'Failed';
        }
    });

    clearBtn.addEventListener('click', () => {
        messages = [];
        messagesArea.innerHTML = '';
        appendMessage('assistant', 'Chat cleared.');
    });

    // Workers Dashboard
    async function fetchWorkers() {
        try {
            const res = await fetch('/workers', { headers: getHeaders() });
            if (res.status === 401) throw new Error('Unauthorized — enter the Gateway API key in the sidebar');
            if (res.status === 503) throw new Error('Gateway auth is not configured (set GATEWAY_API_KEYS)');
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            const tbody = document.getElementById('workers-tbody');
            document.getElementById('workers-alive').textContent = `${data.alive} of ${data.total} alive`;

            const entries = Object.entries(data.workers);
            if (entries.length === 0) {
                tbody.innerHTML = '<tr class="empty-row"><td colspan="6">No workers registered. If workers are running, check that WORKER_SHARED_SECRET is set and matches the gateway.</td></tr>';
                return;
            }

            const statusClasses = { ready: 'status-ready', OFFLINE: 'status-offline' };
            tbody.innerHTML = entries.map(([name, w]) => {
                const statusClass = statusClasses[w.status] || '';
                const uptime = w.uptime ? `${(w.uptime / 60).toFixed(1)}m` : '-';

                return `
                    <tr>
                        <td>${esc(name)}</td>
                        <td class="mono-cell">${esc(w.host)}:${esc(w.port)}</td>
                        <td class="mono-cell">${esc(w.model_name || 'N/A')}</td>
                        <td><span class="status ${statusClass}">${esc(w.status)}</span></td>
                        <td class="num">${esc(w.active_requests)}</td>
                        <td class="num">${esc(uptime)}</td>
                    </tr>
                `;
            }).join('');
        } catch (e) {
            document.getElementById('workers-alive').textContent = '-';
            const tbody = document.getElementById('workers-tbody');
            tbody.innerHTML = `<tr class="empty-row"><td colspan="6" class="error-text">Unable to load workers (${esc(e.message)})</td></tr>`;
        }
    }
    document.getElementById('refresh-workers').addEventListener('click', fetchWorkers);

    // Metrics Dashboard
    async function fetchMetrics() {
        const errEl = document.getElementById('metrics-error');
        try {
            const res = await fetch('/metrics', { headers: getHeaders() });
            if (res.status === 401) throw new Error('Unauthorized — enter the Gateway API key in the sidebar');
            if (res.status === 503) throw new Error('Gateway auth is not configured (set GATEWAY_API_KEYS)');
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            if (errEl) {
                errEl.textContent = '';
                errEl.hidden = true;
            }
            document.getElementById('metric-total').textContent = data.total_requests;
            document.getElementById('metric-success').textContent = data.successful_requests;
            document.getElementById('metric-failed').textContent = data.failed_requests;
            document.getElementById('metric-latency').textContent = Math.round(data.avg_latency_ms);
            document.getElementById('metric-active').textContent = data.active_requests;
            const finished = data.successful_requests + data.failed_requests;
            document.getElementById('metric-rate').textContent =
                finished > 0 ? (data.successful_requests / finished * 100).toFixed(1) : '-';
        } catch (e) {
            if (errEl) {
                errEl.textContent = `Unable to load metrics (${e.message})`;
                errEl.hidden = false;
            }
        }
    }
    document.getElementById('refresh-metrics').addEventListener('click', fetchMetrics);
    
    // Auto-refresh stats occasionally if tabs are open
    setInterval(() => {
        if (!document.getElementById('workers-view').classList.contains('hidden')) fetchWorkers();
        if (!document.getElementById('metrics-view').classList.contains('hidden')) fetchMetrics();
    }, 2000);
});
