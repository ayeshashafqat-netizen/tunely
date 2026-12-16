import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Fetch `fn` whenever `key` changes, and every `interval` ms while interval is truthy.
 * Keeps previous data while refetching (no flash). Data fetched for a different
 * `resetKey` (e.g. another experiment) is never returned.
 */
export function usePoll(fn, { key, resetKey, interval }) {
  const [state, setState] = useState({ data: null, error: null, forKey: undefined });
  const fnRef = useRef(fn);
  fnRef.current = fn;
  const resetRef = useRef(resetKey);
  resetRef.current = resetKey;
  const seq = useRef(0);

  const refresh = useCallback(async () => {
    const my = ++seq.current;
    const forKey = resetRef.current;
    try {
      const data = await fnRef.current();
      if (my === seq.current) setState({ data, error: null, forKey });
    } catch (error) {
      if (my === seq.current)
        setState((s) => ({ data: s.forKey === forKey ? s.data : null, error, forKey }));
    }
  }, []);

  useEffect(() => {
    if (key === null || key === undefined) return undefined;
    refresh();
    if (!interval) return undefined;
    let timer;
    let stopped = false;
    const tick = async () => {
      if (stopped) return;
      if (!document.hidden) await refresh();
      if (!stopped) timer = setTimeout(tick, interval);
    };
    timer = setTimeout(tick, interval);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [key, interval, refresh]);

  const fresh = state.forKey === resetKey;
  return {
    data: fresh ? state.data : null,
    error: fresh ? state.error : null,
    loading: !fresh,
    refresh,
  };
}

/** Observe an element's content width. */
export function useWidth(fallback = 600) {
  const ref = useRef(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    if (!ref.current) return undefined;
    const ro = new ResizeObserver((entries) => {
      const w = Math.floor(entries[0].contentRect.width);
      if (w > 0) setWidth(w);
    });
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}
