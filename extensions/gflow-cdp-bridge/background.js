// gflow CDP Bridge — MV3 Service Worker
// Official chrome.debugger + Native Messaging CDP relay with strict owned-tab isolation.
// Zero pre-existing user tabs are ever exposed, attached, or closed.

const NATIVE_HOST_NAME = "dev.gflow_cli.cdp_bridge";
const KEEP_ALIVE_ALARM = "gflow-cdp-keepalive";
const CDP_PROTOCOL_VERSION = "1.3";

let port = null;
let reconnectTimer = null;
let reconnectDelayMs = 1000;
const MAX_RECONNECT_DELAY_MS = 15000;

// Strict owned-tab tracking (never contains user tabs).
const ownedTabs = new Set(); // Set<number>
const attachedTabs = new Set(); // Set<number>
const sessionToTab = new Map(); // Map<string, number>
const tabToSession = new Map(); // Map<number, string>
const childSessions = new Map(); // Map<string, number> (child OOPiF/worker sessionId -> tabId)
const browserSessions = new Set(); // Set<string> from Target.attachToBrowserTarget
let nextBrowserSessionSeq = 0;
let gflowWindowId = null;
let autoAttach = false;
let discoverTargets = false;

function targetIdFor(tabId) {
  return `tab-${tabId}`;
}

function sessionIdFor(tabId) {
  return `sess-${tabId}`;
}

function parseTabId(targetId) {
  if (typeof targetId !== "string" || !targetId.startsWith("tab-")) return null;
  const n = Number.parseInt(targetId.slice(4), 10);
  return Number.isInteger(n) ? n : null;
}

function updateBadge() {
  if (!port) {
    chrome.action.setBadgeText({ text: "OFF" });
    chrome.action.setBadgeBackgroundColor({ color: "#6b7280" });
  } else if (ownedTabs.size > 0) {
    chrome.action.setBadgeText({ text: String(ownedTabs.size) });
    chrome.action.setBadgeBackgroundColor({ color: "#2563eb" });
  } else {
    chrome.action.setBadgeText({ text: "ON" });
    chrome.action.setBadgeBackgroundColor({ color: "#16a34a" });
  }
}

function sendToHost(message) {
  if (!port) return;
  try {
    port.postMessage(message);
  } catch (err) {
    console.warn("[gflow-cdp-bridge] postMessage failed:", err);
  }
}

function emitEvent(method, params, sessionId) {
  const msg = { method, params: params || {} };
  if (sessionId) msg.sessionId = sessionId;
  sendToHost(msg);
}

function sendResult(id, result, sessionId) {
  const msg = { id, result: result === undefined ? {} : result };
  if (sessionId) msg.sessionId = sessionId;
  sendToHost(msg);
}

function sendError(id, code, message, sessionId) {
  const msg = { id, error: { code, message: String(message || "CDP error") } };
  if (sessionId) msg.sessionId = sessionId;
  sendToHost(msg);
}

function buildTargetInfo(tab) {
  const tabId = tab.id;
  return {
    targetId: targetIdFor(tabId),
    type: "page",
    title: tab.title || "",
    url: tab.url || tab.pendingUrl || "about:blank",
    attached: attachedTabs.has(tabId),
    canAccessOpener: false,
    browserContextId: "default",
  };
}

function firstAttachedTabId() {
  for (const tabId of attachedTabs) {
    if (ownedTabs.has(tabId)) return tabId;
  }
  return null;
}

async function getOwnedTabInfo(tabId) {
  try {
    const tab = await chrome.tabs.get(tabId);
    return buildTargetInfo(tab);
  } catch {
    return {
      targetId: targetIdFor(tabId),
      type: "page",
      title: "",
      url: "about:blank",
      attached: attachedTabs.has(tabId),
      canAccessOpener: false,
      browserContextId: "default",
    };
  }
}

function forgetTab(tabId, { emitDetach = true, emitDestroy = true } = {}) {
  const wasOwned = ownedTabs.delete(tabId);
  const sid = tabToSession.get(tabId);
  if (sid) {
    tabToSession.delete(tabId);
    sessionToTab.delete(sid);
  }
  for (const [csid, ctab] of Array.from(childSessions.entries())) {
    if (ctab === tabId) childSessions.delete(csid);
  }
  const wasAttached = attachedTabs.delete(tabId);
  if (wasAttached && sid && emitDetach) {
    emitEvent("Target.detachedFromTarget", {
      sessionId: sid,
      targetId: targetIdFor(tabId),
    });
  }
  if (wasOwned && emitDestroy) {
    emitEvent("Target.targetDestroyed", { targetId: targetIdFor(tabId) });
  }
  updateBadge();
}

async function emulateFocus(tabId) {
  try {
    await chrome.debugger.sendCommand({ tabId }, "Emulation.setFocusEmulationEnabled", {
      enabled: true,
    });
  } catch {
    // Non-fatal if tab detached or domain unavailable.
  }
}

async function attachOwnedTab(tabId) {
  if (!attachedTabs.has(tabId)) {
    await chrome.debugger.attach({ tabId }, CDP_PROTOCOL_VERSION);
    attachedTabs.add(tabId);
    await emulateFocus(tabId);
  }
  let sid = tabToSession.get(tabId);
  if (!sid) {
    sid = sessionIdFor(tabId);
    tabToSession.set(tabId, sid);
    sessionToTab.set(sid, tabId);
  }
  return sid;
}

async function closeOwnedTab(tabId) {
  if (!ownedTabs.has(tabId)) return false;
  const sid = tabToSession.get(tabId);
  const wasAttached = attachedTabs.has(tabId);
  if (wasAttached) {
    try {
      await chrome.debugger.detach({ tabId });
    } catch {
      // Tab or debugger may already be detached.
    }
  }
  try {
    await chrome.tabs.remove(tabId);
  } catch {
    // Tab may already be closed.
  }
  forgetTab(tabId, { emitDetach: Boolean(sid && wasAttached), emitDestroy: true });
  return true;
}

async function cleanupAllOwnedTabs() {
  const ids = Array.from(ownedTabs);
  autoAttach = false;
  discoverTargets = false;
  browserSessions.clear();
  childSessions.clear();
  gflowWindowId = null;
  for (const tabId of ids) {
    await closeOwnedTab(tabId);
  }
  updateBadge();
}

async function ensureWindowForCreate(url, newWindow) {
  let reuseWindow = false;
  if (!newWindow && gflowWindowId !== null) {
    try {
      await chrome.windows.get(gflowWindowId);
      reuseWindow = true;
    } catch {
      gflowWindowId = null;
    }
  }
  if (reuseWindow) {
    return await chrome.tabs.create({
      windowId: gflowWindowId,
      url: url || "about:blank",
      active: false,
    });
  }
  if (!newWindow) {
    const wins = await chrome.windows.getAll({ windowTypes: ["normal"] });
    if (wins && wins.length > 0) {
      return await chrome.tabs.create({
        windowId: wins[0].id,
        url: url || "about:blank",
        active: false,
      });
    }
  }
  let win;
  try {
    win = await chrome.windows.create({
      url: url || "about:blank",
      type: "normal",
      state: "minimized",
    });
  } catch {
    win = await chrome.windows.create({
      url: url || "about:blank",
      focused: false,
      type: "normal",
    });
  }
  gflowWindowId = win.id;
  if (win.tabs && win.tabs.length > 0) {
    return win.tabs[0];
  }
  return await chrome.tabs.create({
    windowId: win.id,
    url: url || "about:blank",
    active: false,
  });
}

async function handleCreateTarget(params) {
  const url = (params && params.url) || "about:blank";
  const newWindow = Boolean(params && params.newWindow);
  const tab = await ensureWindowForCreate(url, newWindow);
  const tabId = tab.id;
  ownedTabs.add(tabId);
  const sid = await attachOwnedTab(tabId);
  const targetInfo = buildTargetInfo(tab);
  if (discoverTargets) {
    emitEvent("Target.targetCreated", { targetInfo });
  }
  if (autoAttach) {
    emitEvent("Target.attachedToTarget", {
      sessionId: sid,
      targetInfo,
      waitingForDebugger: false,
    });
  }
  updateBadge();
  return { targetId: targetIdFor(tabId) };
}

async function handleBrowserCommand(msg) {
  const { id, method, params = {}, sessionId: replySessionId } = msg;
  try {
    switch (method) {
      case "Browser.getVersion":
        return sendResult(
          id,
          {
            protocolVersion: CDP_PROTOCOL_VERSION,
            product: `Chrome/${navigator.userAgent.match(/Chrome\/([\d.]+)/)?.[1] || "136.0.0.0"}`,
            revision: "",
            userAgent: navigator.userAgent,
            jsVersion: "",
          },
          replySessionId,
        );
      case "Browser.getBrowserCommandLine":
        return sendResult(id, { arguments: [] }, replySessionId);
      case "Browser.setDownloadBehavior":
      case "Browser.grantPermissions":
      case "Browser.resetPermissions":
      case "Browser.cancelDownload":
      case "Target.disposeBrowserContext":
      case "Runtime.runIfWaitingForDebugger":
        return sendResult(id, {}, replySessionId);
      case "Storage.getCookies": {
        const tabId = firstAttachedTabId();
        if (tabId === null) {
          return sendResult(id, { cookies: [] }, replySessionId);
        }
        let res = null;
        try {
          res = await chrome.debugger.sendCommand({ tabId }, "Storage.getCookies", {});
        } catch {
          try {
            res = await chrome.debugger.sendCommand({ tabId }, "Network.getAllCookies", {});
          } catch {
            return sendResult(id, { cookies: [] }, replySessionId);
          }
        }
        return sendResult(
          id,
          { cookies: Array.isArray(res && res.cookies) ? res.cookies : [] },
          replySessionId,
        );
      }
      case "Storage.setCookies": {
        const cookies = Array.isArray(params && params.cookies) ? params.cookies : [];
        if (cookies.length > 0) {
          const tabId = firstAttachedTabId();
          if (tabId !== null) {
            try {
              await chrome.debugger.sendCommand({ tabId }, "Storage.setCookies", { cookies });
            } catch {
              // Ignore benign Set-Cookie errors so page.request.get still succeeds.
            }
          }
        }
        return sendResult(id, {}, replySessionId);
      }
      case "Target.getTargetInfo": {
        const reqTid = params && params.targetId;
        if (!reqTid || reqTid === "browser") {
          return sendResult(
            id,
            {
              targetInfo: {
                targetId: "browser",
                type: "browser",
                title: "",
                url: "",
                attached: true,
                canAccessOpener: false,
              },
            },
            replySessionId,
          );
        }
        const tabId = parseTabId(reqTid);
        if (tabId === null || !ownedTabs.has(tabId)) {
          return sendError(id, -32000, `Unknown target: ${reqTid}`, replySessionId);
        }
        return sendResult(id, { targetInfo: await getOwnedTabInfo(tabId) }, replySessionId);
      }
      case "Target.attachToBrowserTarget": {
        nextBrowserSessionSeq += 1;
        const bsid = `browser-sess-${nextBrowserSessionSeq}`;
        browserSessions.add(bsid);
        return sendResult(id, { sessionId: bsid }, replySessionId);
      }
      case "Browser.getWindowForTarget": {
        const tabId = parseTabId(params.targetId);
        if (tabId === null || !ownedTabs.has(tabId)) {
          return sendError(id, -32000, `Unknown target: ${params.targetId}`, replySessionId);
        }
        const tab = await chrome.tabs.get(tabId);
        const win = await chrome.windows.get(tab.windowId);
        return sendResult(
          id,
          {
            windowId: win.id,
            bounds: {
              left: win.left ?? 0,
              top: win.top ?? 0,
              width: win.width ?? 1280,
              height: win.height ?? 720,
              windowState: win.state || "normal",
            },
          },
          replySessionId,
        );
      }
      case "Target.getBrowserContexts":
        return sendResult(id, { browserContextIds: [] }, replySessionId);
      case "Target.setDiscoverTargets":
        discoverTargets = Boolean(params.discover);
        if (discoverTargets) {
          for (const tabId of ownedTabs) {
            const targetInfo = await getOwnedTabInfo(tabId);
            emitEvent("Target.targetCreated", { targetInfo });
          }
        }
        return sendResult(id, {}, replySessionId);
      case "Target.setAutoAttach":
        autoAttach = Boolean(params.autoAttach);
        if (autoAttach) {
          for (const tabId of ownedTabs) {
            const sid = await attachOwnedTab(tabId);
            const targetInfo = await getOwnedTabInfo(tabId);
            emitEvent("Target.attachedToTarget", {
              sessionId: sid,
              targetInfo,
              waitingForDebugger: false,
            });
          }
        }
        return sendResult(id, {}, replySessionId);
      case "Target.getTargets": {
        const targetInfos = [];
        for (const tabId of ownedTabs) {
          targetInfos.push(await getOwnedTabInfo(tabId));
        }
        return sendResult(id, { targetInfos }, replySessionId);
      }
      case "Target.createTarget":
        return sendResult(id, await handleCreateTarget(params), replySessionId);
      case "Target.attachToTarget": {
        const tabId = parseTabId(params.targetId);
        if (tabId === null || !ownedTabs.has(tabId)) {
          return sendError(id, -32000, `Unknown target: ${params.targetId}`, replySessionId);
        }
        const sid = await attachOwnedTab(tabId);
        const targetInfo = await getOwnedTabInfo(tabId);
        emitEvent("Target.attachedToTarget", {
          sessionId: sid,
          targetInfo,
          waitingForDebugger: false,
        });
        return sendResult(id, { sessionId: sid }, replySessionId);
      }
      case "Target.detachFromTarget": {
        const sid = params.sessionId;
        if (sid && browserSessions.has(sid)) {
          browserSessions.delete(sid);
          emitEvent("Target.detachedFromTarget", { sessionId: sid, targetId: "browser" });
          return sendResult(id, {}, replySessionId);
        }
        const tabId = sid ? sessionToTab.get(sid) : parseTabId(params.targetId);
        if (tabId !== null && tabId !== undefined && ownedTabs.has(tabId)) {
          try {
            await chrome.debugger.detach({ tabId });
          } catch {
            // Already detached.
          }
          attachedTabs.delete(tabId);
          const oldSid = tabToSession.get(tabId);
          if (oldSid) {
            tabToSession.delete(tabId);
            sessionToTab.delete(oldSid);
            emitEvent("Target.detachedFromTarget", {
              sessionId: oldSid,
              targetId: targetIdFor(tabId),
            });
          }
        }
        return sendResult(id, {}, replySessionId);
      }
      case "Target.closeTarget": {
        const tabId = parseTabId(params.targetId);
        if (tabId === null || !ownedTabs.has(tabId)) {
          return sendError(id, -32000, `Unknown target: ${params.targetId}`, replySessionId);
        }
        const ok = await closeOwnedTab(tabId);
        return sendResult(id, { success: ok }, replySessionId);
      }
      case "Target.activateTarget": {
        const tabId = parseTabId(params.targetId);
        if (tabId === null || !ownedTabs.has(tabId)) {
          return sendError(id, -32000, `Unknown target: ${params.targetId}`, replySessionId);
        }
        await emulateFocus(tabId);
        return sendResult(id, {}, replySessionId);
      }
      default:
        return sendError(
          id,
          -32601,
          `Method not supported by gflow-cdp-bridge: ${method}`,
          replySessionId,
        );
    }
  } catch (err) {
    return sendError(id, -32000, err && err.message ? err.message : String(err), replySessionId);
  }
}

async function handleSessionCommand(msg) {
  const { id, method, params = {}, sessionId } = msg;
  const childTabId = childSessions.get(sessionId);
  if (childTabId !== undefined && ownedTabs.has(childTabId)) {
    try {
      if (method === "Target.setAutoAttach" || method === "Runtime.runIfWaitingForDebugger") {
        try {
          const res = await chrome.debugger.sendCommand(
            { tabId: childTabId, sessionId },
            method,
            params,
          );
          return sendResult(id, res || {}, sessionId);
        } catch {
          return sendResult(id, {}, sessionId);
        }
      }
      const res = await chrome.debugger.sendCommand(
        { tabId: childTabId, sessionId },
        method,
        params,
      );
      return sendResult(id, res || {}, sessionId);
    } catch (err) {
      return sendError(id, -32000, err && err.message ? err.message : String(err), sessionId);
    }
  }
  const tabId = sessionToTab.get(sessionId);
  if (tabId === undefined || !ownedTabs.has(tabId)) {
    return sendError(id, -32001, `Session not found: ${sessionId}`, sessionId);
  }
  try {
    if (method === "Page.close") {
      await closeOwnedTab(tabId);
      return sendResult(id, {}, sessionId);
    }
    if (method === "Page.bringToFront") {
      await emulateFocus(tabId);
      return sendResult(id, {}, sessionId);
    }
    if (method === "Target.setAutoAttach" || method === "Runtime.runIfWaitingForDebugger") {
      try {
        const res = await chrome.debugger.sendCommand({ tabId }, method, params);
        return sendResult(id, res || {}, sessionId);
      } catch {
        return sendResult(id, {}, sessionId);
      }
    }
    const res = await chrome.debugger.sendCommand({ tabId }, method, params);
    return sendResult(id, res || {}, sessionId);
  } catch (err) {
    return sendError(id, -32000, err && err.message ? err.message : String(err), sessionId);
  }
}

function onHostMessage(msg) {
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "client_disconnected") {
    void cleanupAllOwnedTabs();
    return;
  }
  if (msg.type === "ping") {
    sendToHost({ type: "pong" });
    return;
  }
  if (typeof msg.method !== "string") return;
  if (msg.sessionId && !browserSessions.has(msg.sessionId)) {
    void handleSessionCommand(msg);
  } else {
    void handleBrowserCommand(msg);
  }
}

function scheduleReconnect() {
  if (reconnectTimer !== null) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    connectNative();
  }, reconnectDelayMs);
  reconnectDelayMs = Math.min(reconnectDelayMs * 2, MAX_RECONNECT_DELAY_MS);
}

function connectNative() {
  if (port) return;
  try {
    const nextPort = chrome.runtime.connectNative(NATIVE_HOST_NAME);
    port = nextPort;
    reconnectDelayMs = 1000;
    nextPort.onMessage.addListener(onHostMessage);
    nextPort.onDisconnect.addListener(() => {
      if (port === nextPort) {
        port = null;
      }
      updateBadge();
      scheduleReconnect();
    });
    updateBadge();
  } catch (err) {
    console.warn("[gflow-cdp-bridge] connectNative failed:", err);
    port = null;
    updateBadge();
    scheduleReconnect();
  }
}

chrome.debugger.onEvent.addListener((source, method, params) => {
  const tabId = source && source.tabId;
  if (tabId === undefined || !ownedTabs.has(tabId)) return;
  const sid = tabToSession.get(tabId);
  if (!sid) return;
  if (method === "Target.attachedToTarget" && params && params.sessionId) {
    childSessions.set(params.sessionId, tabId);
  } else if (method === "Target.detachedFromTarget" && params && params.sessionId) {
    childSessions.delete(params.sessionId);
  }
  const outSid = (source && source.sessionId) || sid;
  emitEvent(method, params || {}, outSid);
});

chrome.debugger.onDetach.addListener((source) => {
  const tabId = source && source.tabId;
  if (tabId === undefined || !ownedTabs.has(tabId)) return;
  const sid = tabToSession.get(tabId);
  attachedTabs.delete(tabId);
  if (sid) {
    tabToSession.delete(tabId);
    sessionToTab.delete(sid);
    emitEvent("Target.detachedFromTarget", {
      sessionId: sid,
      targetId: targetIdFor(tabId),
    });
  }
});

chrome.tabs.onRemoved.addListener((tabId) => {
  if (!ownedTabs.has(tabId)) return;
  forgetTab(tabId, { emitDetach: true, emitDestroy: true });
});

chrome.windows.onRemoved.addListener((windowId) => {
  if (windowId === gflowWindowId) {
    gflowWindowId = null;
  }
});

chrome.alarms.create(KEEP_ALIVE_ALARM, { periodInMinutes: 0.4 });
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === KEEP_ALIVE_ALARM && !port) {
    connectNative();
  }
});

chrome.action.onClicked.addListener(() => {
  if (port) {
    try {
      port.disconnect();
    } catch {
      // Ignore disconnect errors.
    }
    port = null;
  }
  reconnectDelayMs = 1000;
  connectNative();
});

chrome.runtime.onStartup.addListener(connectNative);
chrome.runtime.onInstalled.addListener(connectNative);

connectNative();
