/**
 * AgroVision AI — Theme Switcher, Drag & Drop Upload, and UX Helpers
 */

(function initThemeImmediately() {
    const savedTheme = localStorage.getItem("agrovision_theme") || "emerald";
    document.documentElement.setAttribute("data-theme", savedTheme);
})();

document.addEventListener("DOMContentLoaded", () => {
    // 0. Theme Switcher Controls
    const themeOptions = document.querySelectorAll("[data-set-theme]");
    const activeThemeLabel = document.getElementById("activeThemeLabel");
    const themeNames = {
        emerald: "Emerald Mist",
        midnight: "Midnight Forest",
        harvest: "Golden Harvest",
    };

    const applyTheme = (theme) => {
        document.documentElement.setAttribute("data-theme", theme);
        localStorage.setItem("agrovision_theme", theme);
        if (activeThemeLabel) {
            activeThemeLabel.textContent = themeNames[theme] || "Theme";
        }
        themeOptions.forEach((opt) => {
            opt.classList.toggle("active", opt.getAttribute("data-set-theme") === theme);
        });
    };

    applyTheme(localStorage.getItem("agrovision_theme") || "emerald");

    themeOptions.forEach((btn) => {
        btn.addEventListener("click", (e) => {
            e.preventDefault();
            applyTheme(btn.getAttribute("data-set-theme"));
        });
    });

    // 0b. Interactive Prevention Checklist Persistence
    document.querySelectorAll("[data-checklist-key]").forEach((box) => {
        const storageKey = box.getAttribute("data-checklist-key");
        const checks = box.querySelectorAll(".prevention-check");
        const progText = box.querySelector(".checklist-progress-text");
        const progBar = box.querySelector(".checklist-progress-bar");
        let saved = {};
        try {
            saved = JSON.parse(localStorage.getItem(storageKey) || "{}");
        } catch (_e) {
            saved = {};
        }

        const refreshProgress = () => {
            let done = 0;
            checks.forEach((chk) => {
                if (chk.checked) done += 1;
            });
            const total = checks.length || 1;
            const pct = Math.round((done / total) * 100);
            if (progText) progText.textContent = `${done} / ${checks.length} Completed`;
            if (progBar) progBar.style.width = `${pct}%`;
        };

        checks.forEach((chk) => {
            const id = chk.getAttribute("data-item-id");
            if (saved[id]) chk.checked = true;
            chk.addEventListener("change", () => {
                saved[id] = chk.checked;
                localStorage.setItem(storageKey, JSON.stringify(saved));
                refreshProgress();
            });
        });
        refreshProgress();
    });

    // 1. Password visibility toggles
    document.querySelectorAll("[data-toggle-password]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const targetId = btn.getAttribute("data-toggle-password");
            const input = document.getElementById(targetId);
            if (!input) return;
            const isPassword = input.type === "password";
            input.type = isPassword ? "text" : "password";
            const icon = btn.querySelector("i");
            if (icon) {
                icon.classList.toggle("fa-eye", !isPassword);
                icon.classList.toggle("fa-eye-slash", isPassword);
            }
        });
    });

    // 2. Drag & Drop Leaf Upload Handler
    const dropZone = document.getElementById("leafDropZone");
    const fileInput = document.getElementById("leafFileInput");
    const previewContainer = document.getElementById("previewContainer");
    const previewImg = document.getElementById("previewImage");
    const fileMeta = document.getElementById("fileMetaInfo");
    const clientError = document.getElementById("clientUploadError");
    const analyzeBtn = document.getElementById("analyzeSubmitBtn");
    const detectForm = document.getElementById("detectForm");
    const loadingOverlay = document.getElementById("analysisLoadingOverlay");
    const clearBtn = document.getElementById("clearSelectedImage");

    if (dropZone && fileInput) {
        const maxMb = Number(dropZone.getAttribute("data-max-mb") || "5");
        const maxBytes = maxMb * 1024 * 1024;
        const allowedTypes = ["image/jpeg", "image/jpg", "image/png"];

        const showClientError = (msg) => {
            if (!clientError) return;
            clientError.textContent = msg;
            clientError.classList.remove("d-none");
            if (analyzeBtn) analyzeBtn.disabled = true;
        };

        const hideClientError = () => {
            if (!clientError) return;
            clientError.classList.add("d-none");
            clientError.textContent = "";
        };

        const resetPreview = () => {
            fileInput.value = "";
            if (previewContainer) previewContainer.classList.add("d-none");
            if (previewImg) previewImg.src = "";
            if (fileMeta) fileMeta.textContent = "";
            if (analyzeBtn) analyzeBtn.disabled = true;
            hideClientError();
        };

        const handleFile = (file) => {
            hideClientError();
            if (!file) {
                resetPreview();
                return;
            }

            const ext = file.name.split(".").pop().toLowerCase();
            if (!["jpg", "jpeg", "png"].includes(ext) && !allowedTypes.includes(file.type)) {
                resetPreview();
                showClientError("Invalid file format. Please upload a JPG, JPEG, or PNG leaf image.");
                return;
            }

            if (file.size > maxBytes) {
                resetPreview();
                showClientError(`Image exceeds ${maxMb} MB limit. Please choose a smaller file.`);
                return;
            }

            const reader = new FileReader();
            reader.onload = (evt) => {
                if (previewImg) previewImg.src = evt.target.result;
                if (previewContainer) previewContainer.classList.remove("d-none");
                if (fileMeta) {
                    const kb = (file.size / 1024).toFixed(1);
                    fileMeta.textContent = `${file.name} (${kb} KB)`;
                }
                if (analyzeBtn) analyzeBtn.disabled = false;
            };
            reader.readAsDataURL(file);
        };

        dropZone.addEventListener("click", (e) => {
            if (e.target.closest("#clearSelectedImage")) return;
            fileInput.click();
        });

        dropZone.addEventListener("dragover", (e) => {
            e.preventDefault();
            dropZone.classList.add("drag-over");
        });

        dropZone.addEventListener("dragleave", () => {
            dropZone.classList.remove("drag-over");
        });

        dropZone.addEventListener("drop", (e) => {
            e.preventDefault();
            dropZone.classList.remove("drag-over");
            if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                const dt = new DataTransfer();
                dt.items.add(e.dataTransfer.files[0]);
                fileInput.files = dt.files;
                handleFile(e.dataTransfer.files[0]);
            }
        });

        fileInput.addEventListener("change", () => {
            if (fileInput.files && fileInput.files.length > 0) {
                handleFile(fileInput.files[0]);
            }
        });

        if (clearBtn) {
            clearBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                resetPreview();
            });
        }

        if (detectForm) {
            detectForm.addEventListener("submit", () => {
                if (fileInput.files && fileInput.files.length > 0 && loadingOverlay) {
                    loadingOverlay.classList.add("active");
                }
            });
        }
    }
});
