const icons = {
  flask: '<path d="M9 3h6M10 3v6L4 18.5A1.65 1.65 0 0 0 5.5 21h13a1.65 1.65 0 0 0 1.5-2.5L14 9V3M8 13h8"/>',
  history: '<path d="M3 4v5h5M3.5 8.5a9 9 0 1 1-.1 6M12 7v5l3 2"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.25 9a2.8 2.8 0 0 1 5.55.5c0 2.5-2.8 2.1-2.8 4.3M12 17h.02" />',
  info: '<circle cx="12" cy="12" r="9.5"/><path d="M12 11v5.3M12 7.5v.1"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 15v4a1.5 1.5 0 0 0 1.5 1.5h13A1.5 1.5 0 0 0 20 19v-4"/>',
  upload: '<path d="M12 15V3m-5 5 5-5 5 5M4 15v4a1.5 1.5 0 0 0 1.5 1.5h13A1.5 1.5 0 0 0 20 19v-4"/>',
  cube: '<path d="m11 2.5-7 4a2 2 0 0 0-1 1.7v7.6a2 2 0 0 0 1 1.7l7 4a2 2 0 0 0 2 0l7-4a2 2 0 0 0 1-1.7V8.2a2 2 0 0 0-1-1.7l-7-4a2 2 0 0 0-2 0ZM4 7.2l8 4.6 8-4.6M12 12v9m-4-16.6 8 4.7"/>',
  code: '<path d="m7 6-5 6 5 6m10-12 5 6-5 6M14 3l-4 18"/>',
  chevron: '<path d="m6 9 6 6 6-6"/>', right:'<path d="m9 6 6 6-6 6"/>',
  settings: '<path d="M3 6h4m5 0h9M3 12h11m5 0h2M3 18h5m5 0h8"/><circle cx="9.5" cy="6" r="2.35"/><circle cx="16.5" cy="12" r="2.35"/><circle cx="10.5" cy="18" r="2.35"/>',
  reset: '<path d="M3 4v5h5M3.8 8.5A8.75 8.75 0 1 1 4 16"/>',
  sheet: '<path d="M13.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8.5L13.5 2Zm0 0v5a1.5 1.5 0 0 0 1.5 1.5h5M8 12h8m-8 3h8m-8 3h8m-5-6v6"/>',
  plus: '<path d="M5 12h14M12 5v14"/>', minus: '<path d="M5 12h14"/>',
  play: '<path d="M6 4.8c0-1 1-1.55 1.85-1L20 11c.77.47.77 1.53 0 2L7.85 20.2c-.85.55-1.85 0-1.85-1Z" stroke-width="1" fill="currentColor"/>',
  stop: '<rect fill="currentColor" x="5" y="5" width="14" height="14" rx="1"/>',
  expand: '<path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5"/>',
  shrink: '<path d="M9 4v5H4m16 0h-5V4M4 15h5v5m6 0v-5h5"/>',
  down:'<path d="M12 4v16m-6-6 6 6 6-6"/>', up:'<path d="M12 20V4m-6 6 6-6 6 6"/>',
  activity:'<path d="M2 12h5l4-9 4 18 3-9h4"/>', x:'<path d="m6 6 12 12M6 18 18 6"/>',
  trash:'<path d="M3 6h18M9 6V3h6v3m-10 0 1 13a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2l1-13m-9 4v7m4-7v7"/>'
};
function icon(name) {
  return '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + icons[name] + '</svg>';
}
document.querySelectorAll('[data-icon]').forEach(el => el.outerHTML = icon(el.dataset.icon));
