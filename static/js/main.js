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

    const themeBtn = document.getElementById("themeDropdownBtn");
    const themeMenu = document.getElementById("themeDropdownMenu");
    if (themeBtn && themeMenu && typeof window.bootstrap === "undefined") {
        themeBtn.addEventListener("click", (e) => {
            e.preventDefault();
            e.stopPropagation();
            themeMenu.classList.toggle("show");
            themeBtn.setAttribute("aria-expanded", themeMenu.classList.contains("show") ? "true" : "false");
        });
        document.addEventListener("click", () => {
            themeMenu.classList.remove("show");
            themeBtn.setAttribute("aria-expanded", "false");
        });
    }

    themeOptions.forEach((btn) => {
        btn.addEventListener("click", (e) => {
            e.preventDefault();
            applyTheme(btn.getAttribute("data-set-theme"));
            if (themeMenu) themeMenu.classList.remove("show");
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
        const maxMb = Number(dropZone.getAttribute("data-max-mb") || "10");
        const maxBytes = maxMb * 1024 * 1024;
        const fetchUrlEndpoint = dropZone.getAttribute("data-fetch-url") || "/api/fetch-web-image";
        const webUrlInput = document.getElementById("webImageUrlInput");
        const loadWebBtn = document.getElementById("loadWebImageBtn");
        const allowedExts = ["jpg", "jpeg", "png", "webp", "jfif", "bmp", "tif", "tiff"];
        const allowedTypes = [
            "image/jpeg",
            "image/jpg",
            "image/png",
            "image/webp",
            "image/bmp",
            "image/tiff",
        ];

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
            if (webUrlInput) webUrlInput.value = "";
            if (previewContainer) previewContainer.classList.add("d-none");
            if (previewImg) previewImg.src = "";
            if (fileMeta) fileMeta.textContent = "";
            if (analyzeBtn) analyzeBtn.disabled = true;
            hideClientError();
        };

        const attachFileToInput = (file) => {
            const dt = new DataTransfer();
            dt.items.add(file);
            fileInput.files = dt.files;
        };

        const handleFile = (file, sourceTag = "") => {
            hideClientError();
            if (!file) {
                resetPreview();
                return;
            }

            const mimeLow = (file.type || "").toLowerCase();
            const rawName = file.name || "pasted_leaf.png";
            const ext = rawName.includes(".") ? rawName.split(".").pop().toLowerCase() : "";
            const mimeIsImage = mimeLow.startsWith("image/") && mimeLow !== "image/gif";
            if (!allowedExts.includes(ext) && !allowedTypes.includes(mimeLow) && !mimeIsImage) {
                resetPreview();
                showClientError("Invalid file format. Please use a JPG, PNG, WebP, BMP, or TIFF leaf image.");
                return;
            }

            if (file.size > maxBytes) {
                resetPreview();
                showClientError(`Image exceeds ${maxMb} MB limit. Please choose a smaller image.`);
                return;
            }

            const reader = new FileReader();
            reader.onload = (evt) => {
                if (previewImg) previewImg.src = evt.target.result;
                if (previewContainer) previewContainer.classList.remove("d-none");
                if (fileMeta) {
                    const kb = (file.size / 1024).toFixed(1);
                    const prefix = sourceTag ? `${sourceTag}: ` : "";
                    fileMeta.textContent = `${prefix}${rawName} (${kb} KB)`;
                }
                if (analyzeBtn) analyzeBtn.disabled = false;
            };
            reader.readAsDataURL(file);
        };

        const normalizeImageFile = (file, fallbackBase = "pasted_leaf") => {
            const mime = (file.type || "image/png").toLowerCase();
            const mimeExtMap = {
                "image/jpeg": "jpg",
                "image/jpg": "jpg",
                "image/png": "png",
                "image/webp": "webp",
                "image/bmp": "bmp",
                "image/tiff": "tiff",
            };
            const ext = mimeExtMap[mime] || "png";
            const hasExt = file.name && /\.[a-z0-9]{2,5}$/i.test(file.name);
            const safeName = hasExt ? file.name : `${fallbackBase}.${ext}`;
            return new File([file], safeName, { type: mime });
        };

        const dataUrlToFile = async (dataUrl, filename = "web_leaf.jpg") => {
            const resp = await fetch(dataUrl);
            const blob = await resp.blob();
            return normalizeImageFile(new File([blob], filename, { type: blob.type || "image/jpeg" }), "web_leaf");
        };

        const extractImageSrcFromHtml = (html) => {
            if (!html) return "";
            const doc = new DOMParser().parseFromString(html, "text/html");
            const img = doc.querySelector("img[src]");
            return img ? img.getAttribute("src") || "" : "";
        };

        const loadImageFromUrlOrDataUri = async (rawSrc, sourceLabel = "Web Image") => {
            const src = (rawSrc || "").trim();
            if (!src) return;
            hideClientError();

            if (src.startsWith("data:image/")) {
                try {
                    const file = await dataUrlToFile(src, "pasted_web_leaf");
                    attachFileToInput(file);
                    handleFile(file, sourceLabel);
                    return;
                } catch (_err) {
                    showClientError("Could not decode pasted inline image data.");
                    return;
                }
            }

            if (/^https?:\/\//i.test(src)) {
                if (loadWebBtn) {
                    loadWebBtn.disabled = true;
                    loadWebBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin me-1"></i> Loading...';
                }
                try {
                    const csrfInput = detectForm ? detectForm.querySelector('input[name="csrf_token"]') : null;
                    const resp = await fetch(fetchUrlEndpoint, {
                        method: "POST",
                        headers: {
                            "Content-Type": "application/json",
                            ...(csrfInput ? { "X-CSRFToken": csrfInput.value } : {}),
                        },
                        body: JSON.stringify({ url: src }),
                    });
                    const data = await resp.json();
                    if (!resp.ok || !data.ok) {
                        showClientError(data.error || "Could not load image from that URL.");
                        return;
                    }
                    const file = await dataUrlToFile(data.data_url, data.filename || "web_leaf.jpg");
                    attachFileToInput(file);
                    if (webUrlInput) webUrlInput.value = src;
                    handleFile(file, sourceLabel);
                } catch (_err) {
                    showClientError("Network error while fetching web image. Try right-click -> 'Copy image' and press Ctrl+V.");
                } finally {
                    if (loadWebBtn) {
                        loadWebBtn.disabled = false;
                        loadWebBtn.textContent = "Load from URL";
                    }
                }
            } else {
                showClientError("Please paste an image or a valid https:// image URL.");
            }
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

        dropZone.addEventListener("drop", async (e) => {
            e.preventDefault();
            dropZone.classList.remove("drag-over");
            const dt = e.dataTransfer;
            if (dt.files && dt.files.length > 0) {
                const file = normalizeImageFile(dt.files[0]);
                attachFileToInput(file);
                handleFile(file);
                return;
            }
            // Handle dragging an image directly from Google Images or another browser tab
            const htmlSrc = extractImageSrcFromHtml(dt.getData("text/html"));
            const uriSrc = dt.getData("text/uri-list") || dt.getData("text/plain") || "";
            const candidate = htmlSrc || uriSrc.split(/\r?\n/)[0];
            if (candidate) {
                await loadImageFromUrlOrDataUri(candidate, "Dragged from Web");
            }
        });

        // Global Ctrl+V clipboard paste support (copied images from Google / websites / screenshots)
        window.addEventListener("paste", async (e) => {
            const cd = e.clipboardData || window.clipboardData;
            if (!cd) return;

            // 1. Direct binary image blob in clipboard ("Copy image" or screenshot)
            if (cd.items) {
                for (const item of cd.items) {
                    if (item.kind === "file" && item.type.startsWith("image/")) {
                        e.preventDefault();
                        const blob = item.getAsFile();
                        if (blob) {
                            const file = normalizeImageFile(blob, "pasted_leaf");
                            attachFileToInput(file);
                            handleFile(file, "Pasted Image");
                            return;
                        }
                    }
                }
            }
            if (cd.files && cd.files.length > 0 && (cd.files[0].type || "").startsWith("image/")) {
                e.preventDefault();
                const file = normalizeImageFile(cd.files[0], "pasted_leaf");
                attachFileToInput(file);
                handleFile(file, "Pasted Image");
                return;
            }

            // 2. Copied HTML <img src="..."> or image URL from browser
            const htmlSrc = extractImageSrcFromHtml(cd.getData("text/html"));
            const textSrc = (cd.getData("text/plain") || "").trim();
            const isUrlInputFocused = document.activeElement === webUrlInput;
            const targetTag = (document.activeElement && document.activeElement.tagName) || "";
            if (!isUrlInputFocused && (targetTag === "INPUT" || targetTag === "TEXTAREA")) {
                return;
            }
            if (htmlSrc && (htmlSrc.startsWith("data:image/") || /^https?:\/\//i.test(htmlSrc))) {
                e.preventDefault();
                await loadImageFromUrlOrDataUri(htmlSrc, "Copied from Web");
            } else if (textSrc && (textSrc.startsWith("data:image/") || /^https?:\/\//i.test(textSrc))) {
                e.preventDefault();
                await loadImageFromUrlOrDataUri(textSrc, "Pasted URL");
            }
        });

        if (loadWebBtn && webUrlInput) {
            loadWebBtn.addEventListener("click", () => {
                loadImageFromUrlOrDataUri(webUrlInput.value, "Web Image");
            });
            webUrlInput.addEventListener("keydown", (e) => {
                if (e.key === "Enter") {
                    e.preventDefault();
                    loadImageFromUrlOrDataUri(webUrlInput.value, "Web Image");
                }
            });
        }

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
                const hasFile = fileInput.files && fileInput.files.length > 0;
                const hasUrl = webUrlInput && webUrlInput.value.trim().length > 0;
                if ((hasFile || hasUrl) && loadingOverlay) {
                    loadingOverlay.classList.add("active");
                }
            });
        }
    }

    // 3. Scroll-Reveal Staggered Entrance (including Bento 3D & Architecture cards)
    const revealTargets = document.querySelectorAll(
        ".kpi-card, .crop-tile, .disease-card, .step-pill, .bento-card, .arch-node"
    );
    if (revealTargets.length > 0) {
        if ("IntersectionObserver" in window) {
            const observer = new IntersectionObserver(
                (entries) => {
                    entries.forEach((entry) => {
                        if (entry.isIntersecting) {
                            entry.target.classList.add("is-visible");
                            observer.unobserve(entry.target);
                        }
                    });
                },
                { threshold: 0.08, rootMargin: "0px 0px -20px 0px" }
            );
            revealTargets.forEach((el, idx) => {
                el.style.setProperty("--stagger", String(idx % 4));
                el.classList.add("reveal-on-scroll");
                observer.observe(el);
            });
        }
    }

    // 4. Smooth KPI Count-Up Animation
    document.querySelectorAll("[data-countup]").forEach((el) => {
        const target = parseInt(el.getAttribute("data-countup") || "0", 10);
        if (!Number.isFinite(target) || target <= 0) return;
        const duration = 550;
        const start = performance.now();
        const step = (now) => {
            const progress = Math.min((now - start) / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            el.textContent = String(Math.round(target * eased));
            if (progress < 1) requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
    });

    // 5. Pointer-Tracked Radial Spotlight & 3D Perspective Tilt
    if (
        window.matchMedia("(pointer: fine)").matches &&
        !window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ) {
        document.querySelectorAll(".crop-tile, .kpi-card, .agro-card, .bento-card, .arch-node").forEach((card) => {
            card.addEventListener("mousemove", (e) => {
                const rect = card.getBoundingClientRect();
                card.style.setProperty("--mx", `${Math.round(e.clientX - rect.left)}px`);
                card.style.setProperty("--my", `${Math.round(e.clientY - rect.top)}px`);
            });
        });

        document.querySelectorAll("[data-tilt-3d]").forEach((el) => {
            const maxTilt = Number(el.getAttribute("data-tilt-max") || "7");
            el.addEventListener("mousemove", (e) => {
                const rect = el.getBoundingClientRect();
                const px = (e.clientX - rect.left) / rect.width - 0.5;
                const py = (e.clientY - rect.top) / rect.height - 0.5;
                const rx = (-py * maxTilt * 2).toFixed(2);
                const ry = (px * maxTilt * 2).toFixed(2);
                el.style.transform = `perspective(1100px) rotateX(${rx}deg) rotateY(${ry}deg) translateZ(4px)`;
            });
            el.addEventListener("mouseleave", () => {
                el.style.transform = "";
            });
        });
    }
});
