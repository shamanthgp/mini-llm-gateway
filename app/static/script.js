document.addEventListener('DOMContentLoaded', () => {
    const apiKeyInput = document.getElementById('api-key-input');
    
    if (localStorage.getItem('gateway_api_key')) {
        apiKeyInput.value = localStorage.getItem('gateway_api_key');
    }
    
    apiKeyInput.addEventListener('input', (e) => {
        localStorage.setItem('gateway_api_key', e.target.value.trim());
    });
    
    function esc(value) {
        return String(value).replace(/[&<>"']/g, (c) => (
            { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
        ));
    }

    function renderMarkdown(text) {
        const rawHtml = typeof marked !== 'undefined' ? marked.parse(text || '') : esc(text || '');
        if (typeof DOMPurify !== 'undefined') {
            return DOMPurify.sanitize(rawHtml);
        }
        return esc(text || '');
    }

    function getHeaders() {
        const headers = { 'Content-Type': 'application/json' };
        const key = localStorage.getItem('gateway_api_key');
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
        messages.push({ role: 'user', content: text });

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
                        try {
                            const data = JSON.parse(dataStr);
                            if (data.error) throw new Error(data.error.message || data.error);
                            if (data.choices && data.choices[0].delta && data.choices[0].delta.content) {
                                aiText += data.choices[0].delta.content;
                                contentDiv.innerHTML = renderMarkdown(aiText);
                                messagesArea.scrollTop = messagesArea.scrollHeight;
                            }
                            
                            document.getElementById('debug-req-id').textContent = `${data.id || '-'}`;
                            document.getElementById('debug-latency').textContent = `${Date.now() - startTime}ms`;
                        } catch (e) {
                            if (e.message !== "Unexpected end of JSON input" && !e.message.includes("JSON")) {
                                throw e; // Rethrow if it's our own Gateway error
                            }
                        }
                    }
                }
            }
            messages.push({ role: 'assistant', content: aiText });
        } catch (error) {
            contentDiv.innerHTML = `<span style="color:var(--negative)">${esc(error.message)}</span>`;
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
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            const tbody = document.getElementById('workers-tbody');
            tbody.innerHTML = '';
            
            const entries = Object.entries(data.workers);
            if (entries.length === 0) {
                tbody.innerHTML = '<tr class="empty-row"><td colspan="6">No workers registered</td></tr>';
                return;
            }

            tbody.innerHTML = entries.map(([name, w]) => {
                const isReady = w.status === 'ready';
                const statusClass = isReady ? 'status-ready' : 'status-offline';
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
            console.error('Failed to fetch workers', e);
        }
    }
    document.getElementById('refresh-workers').addEventListener('click', fetchWorkers);

    // Metrics Dashboard
    async function fetchMetrics() {
        try {
            const res = await fetch('/metrics', { headers: getHeaders() });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            document.getElementById('metric-total').textContent = data.total_requests;
            document.getElementById('metric-success').textContent = data.successful_requests;
            document.getElementById('metric-failed').textContent = data.failed_requests;
            document.getElementById('metric-latency').textContent = Math.round(data.avg_latency_ms);
            document.getElementById('metric-active').textContent = data.active_requests;
            const finished = data.successful_requests + data.failed_requests;
            document.getElementById('metric-rate').textContent =
                finished > 0 ? (data.successful_requests / finished * 100).toFixed(1) : '-';
        } catch (e) {
            console.error('Failed to fetch metrics', e);
        }
    }
    document.getElementById('refresh-metrics').addEventListener('click', fetchMetrics);
    
    // Auto-refresh stats occasionally if tabs are open
    setInterval(() => {
        if (!document.getElementById('workers-view').classList.contains('hidden')) fetchWorkers();
        if (!document.getElementById('metrics-view').classList.contains('hidden')) fetchMetrics();
    }, 2000);
});
