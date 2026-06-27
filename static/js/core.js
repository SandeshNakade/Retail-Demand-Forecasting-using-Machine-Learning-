/* ===== CORE UTILITIES ===== */
const API = (() => {
  if (window.location.origin && window.location.origin !== "null") {
    return window.location.origin;
  }
  return "http://127.0.0.1:5000";
})();
const chartInstances = {};
const COLORS = {
  accent: "#00d9a3",
  accent2: "#0099ff",
  accent3: "#ff4757",
  accent4: "#ffa502",
  bg: "#232333",
  grid: "rgba(255,255,255,0.08)",
};
const PALETTE = [
  "#00d9a3",
  "#3b82f6",
  "#ff4757",
  "#ffa502",
  "#667eea",
  "#00bbf9",
  "#f15bb5",
  "#fee440",
];
const CAT_COLORS = {
  Clothing: "#00d9a3",
  Electronics: "#0099ff",
  Groceries: "#ff4757",
};
function getCatColors(labels) {
  return labels.map(
    (l) => CAT_COLORS[l] || PALETTE[labels.indexOf(l) % PALETTE.length],
  );
}
let appData = {};

function chartOpts(title, type) {
  return {
    responsive: true,
    maintainAspectRatio: true,
    plugins: {
      legend: { labels: { color: "#94a3b8", font: { family: "Inter" } } },
      title: {
        display: !!title,
        text: title,
        color: "#e2e8f0",
        font: { size: 14, family: "Inter", weight: "700" },
      },
    },
    scales:
      type === "pie" || type === "doughnut"
        ? {}
        : {
            x: {
              ticks: { color: "#94a3b8", font: { size: 11 } },
              grid: { color: COLORS.grid },
            },
            y: {
              ticks: { color: "#94a3b8", font: { size: 11 } },
              grid: { color: COLORS.grid },
            },
          },
  };
}

function makeChart(id, type, data, options) {
  if (chartInstances[id]) {
    chartInstances[id].destroy();
  }
  const ctx = document.getElementById(id);
  if (!ctx) return null;
  const c = new Chart(ctx, {
    type,
    data,
    options: Object.assign(chartOpts(null, type), options || {}),
  });
  chartInstances[id] = c;
  return c;
}

async function api(path, opts) {
  try {
    const r = await fetch(API + path, opts);
    return await r.json();
  } catch (e) {
    console.error("API Error:", e);
    return null;
  }
}

function fmt$(n) {
  if (n >= 1e6) return "$" + (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return "$" + (n / 1e3).toFixed(1) + "K";
  return "$" + n.toFixed(0);
}

function populateSelect(id, items) {
  const el = document.getElementById(id);
  if (!el) return;
  el.innerHTML = items
    .map((i) => `<option value="${i}">${i}</option>`)
    .join("");
}

function createParticles() {
  const c = document.getElementById("particles-container");
  if (!c) return;
  for (let i = 0; i < 30; i++) {
    const p = document.createElement("div");
    p.className = "particle";
    const s = Math.random() * 6 + 2;
    p.style.cssText = `width:${s}px;height:${s}px;left:${Math.random() * 100}%;top:${Math.random() * 100}%;animation-duration:${Math.random() * 4 + 4}s;animation-delay:${Math.random() * 3}s;opacity:${Math.random() * 0.5 + 0.1}`;
    c.appendChild(p);
  }
}

function updateClock() {
  const el = document.getElementById("currentTime");
  if (el)
    el.textContent = new Date().toLocaleTimeString("en-US", {
      hour: "2-digit",
      minute: "2-digit",
    });
}

/* ===== NAVIGATION ===== */
function enterDashboard() {
  document.getElementById("landing-page").style.display = "none";
  document.getElementById("main-app").style.display = "flex";
  loadDashboard();
}
function backToLanding() {
  document.getElementById("main-app").style.display = "none";
  document.getElementById("landing-page").style.display = "block";
}
function scrollToFeatures() {
  document.getElementById("features").scrollIntoView({ behavior: "smooth" });
}

function navigateTo(page) {
  document
    .querySelectorAll(".page")
    .forEach((p) => p.classList.remove("active"));
  document
    .querySelectorAll(".nav-item")
    .forEach((n) => n.classList.remove("active"));
  const el = document.getElementById("page-" + page);
  if (el) {
    el.classList.add("active");
    el.style.animation = "none";
    el.offsetHeight;
    el.style.animation = "fadeInUp .5s ease both";
  }
  const nav = document.querySelector(`.nav-item[data-page="${page}"]`);
  if (nav) nav.classList.add("active");
  const titles = {
    dashboard: "Dashboard Overview",
    analytics: "Deep Data Analysis",
    models: "AI Model Comparison",
    forecast: "Demand Forecasting",
    whatif: "What-If Simulator",
    alerts: "Alert Center",
    retrain: "Retraining Module",
    upload: "Data Upload",
    about: "About Project",
  };
  document.getElementById("topbarTitle").textContent = titles[page] || "";
  // Load data for page
  if (page === "dashboard") loadDashboard();
  if (page === "analytics") loadAnalytics();
  if (page === "models") loadModels();
  if (page === "alerts") loadAlerts();
  if (page === "retrain") loadMonitor();
  if (page === "upload") loadDataPreview();
  // Close sidebar on mobile
  if (window.innerWidth < 768)
    document.getElementById("sidebar").classList.remove("open");
}

function toggleSidebar() {
  const s = document.getElementById("sidebar");
  if (window.innerWidth < 768) {
    s.classList.toggle("open");
  } else {
    s.classList.toggle("collapsed");
  }
}

/* ===== HERO CHART ===== */
function initHeroChart() {
  const months = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
  ];
  const data = [65, 72, 68, 85, 92, 78, 95, 110, 88, 105, 98, 120];
  makeChart(
    "heroChart",
    "line",
    {
      labels: months,
      datasets: [
        {
          label: "Predicted Demand",
          data,
          borderColor: COLORS.accent,
          backgroundColor: "rgba(6,214,160,0.1)",
          fill: true,
          tension: 0.4,
          pointRadius: 3,
          pointBackgroundColor: COLORS.accent,
          borderWidth: 2,
        },
      ],
    },
    {
      plugins: { legend: { display: false } },
      scales: {
        x: {
          ticks: { color: "#64748b", font: { size: 10 } },
          grid: { display: false },
        },
        y: {
          ticks: { color: "#64748b", font: { size: 10 } },
          grid: { color: "rgba(255,255,255,0.04)" },
        },
      },
    },
  );
}

/* ===== THEME MANAGEMENT ===== */
function setTheme(themeName) {
  // Set theme
  document.documentElement.setAttribute("data-theme", themeName);
  localStorage.setItem("selectedTheme", themeName);

  // Update active buttons in both menus
  document.querySelectorAll(".theme-option").forEach((btn) => {
    btn.classList.remove("active");
    if (btn.getAttribute("data-theme") === themeName) {
      btn.classList.add("active");
    }
  });

  // Close both menus
  const themeMenu = document.getElementById("themeMenu");
  const themeMenuLanding = document.getElementById("themeMenuLanding");
  if (themeMenu) themeMenu.style.display = "none";
  if (themeMenuLanding) themeMenuLanding.style.display = "none";
}

function toggleThemeMenu() {
  // Try both menu IDs
  const themeMenu = document.getElementById("themeMenu");
  const themeMenuLanding = document.getElementById("themeMenuLanding");

  // Close the other menu if it's open
  if (themeMenu && themeMenuLanding) {
    if (themeMenu.style.display !== "none") {
      themeMenu.style.display = "none";
    } else if (themeMenuLanding.style.display !== "none") {
      themeMenuLanding.style.display = "none";
    } else {
      themeMenuLanding.style.display = "flex";
    }
  } else if (themeMenu) {
    themeMenu.style.display =
      themeMenu.style.display === "none" ? "flex" : "none";
  } else if (themeMenuLanding) {
    themeMenuLanding.style.display =
      themeMenuLanding.style.display === "none" ? "flex" : "none";
  }
}

function initTheme() {
  // Get saved theme or default to dark
  const savedTheme = localStorage.getItem("selectedTheme") || "dark";
  setTheme(savedTheme);
}

// Close theme menu when clicking outside
document.addEventListener("click", (e) => {
  const wrappers = document.querySelectorAll(".theme-switcher-wrapper");
  let clickedOnWrapper = false;

  wrappers.forEach((wrapper) => {
    if (wrapper.contains(e.target)) {
      clickedOnWrapper = true;
    }
  });

  if (!clickedOnWrapper) {
    document.querySelectorAll(".theme-menu").forEach((menu) => {
      menu.style.display = "none";
    });
  }
  createParticles();
  initHeroChart();
  updateClock();
  setInterval(updateClock, 30000);
  // Drag-drop
  const uz = document.getElementById("uploadZone");
  if (uz) {
    uz.addEventListener("dragover", (e) => {
      e.preventDefault();
      uz.classList.add("dragover");
    });
    uz.addEventListener("dragleave", () => uz.classList.remove("dragover"));
    uz.addEventListener("drop", (e) => {
      e.preventDefault();
      uz.classList.remove("dragover");
      if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
    });
    document.getElementById("fileInput").addEventListener("change", (e) => {
      if (e.target.files[0]) uploadFile(e.target.files[0]);
    });
  }
  // Range inputs
  const bindRange = (id, valId, fmt) => {
    const el = document.getElementById(id);
    if (el)
      el.addEventListener("input", () => {
        const v = document.getElementById(valId);
        if (v) v.textContent = fmt ? fmt(el.value) : el.value;
      });
  };
  bindRange("f-month", "f-month-val");
  bindRange("f-discount", "f-discount-val", (v) => parseFloat(v).toFixed(2));
  bindRange("wi-price", "wi-price-val", (v) => "$" + v);
  bindRange("wi-discount", "wi-discount-val", (v) => Math.round(v * 100) + "%");
  bindRange("wi-month", "wi-month-val");
});

// Initialize theme on page load
document.addEventListener("DOMContentLoaded", initTheme);
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initTheme);
} else {
  initTheme();
}
