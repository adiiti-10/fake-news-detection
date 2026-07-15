/* ==================================================================
   script.js
   Client-side behavior for the Fake News Detection System.
   No external JS framework -- vanilla JS is sufficient for this
   scope and keeps the project dependency-free on the frontend.
================================================================== */

document.addEventListener("DOMContentLoaded", function () {

    // ----------------------------------------------------------------
    // 1. Live character counter on the article textarea (index.html)
    // ----------------------------------------------------------------
    const newsTextarea = document.getElementById("news_text");
    const charCountEl = document.getElementById("charCount");

    if (newsTextarea && charCountEl) {
        const updateCharCount = () => {
            charCountEl.textContent = newsTextarea.value.length;
        };
        newsTextarea.addEventListener("input", updateCharCount);
        updateCharCount(); // initialize on page load
    }

    // ----------------------------------------------------------------
    // 2. Clear button -- resets the form
    // ----------------------------------------------------------------
    const clearBtn = document.getElementById("clearBtn");
    if (clearBtn && newsTextarea) {
        clearBtn.addEventListener("click", function () {
            newsTextarea.value = "";
            charCountEl.textContent = "0";
            newsTextarea.focus();
            newsTextarea.classList.remove("is-invalid");
        });
    }

    // ----------------------------------------------------------------
    // 3. Form validation + submit button loading state (index.html)
    // ----------------------------------------------------------------
    const predictForm = document.getElementById("predictForm");
    const predictBtn = document.getElementById("predictBtn");
    const predictBtnText = document.getElementById("predictBtnText");
    const predictSpinner = document.getElementById("predictSpinner");

    if (predictForm) {
        predictForm.addEventListener("submit", function (event) {
            const text = newsTextarea.value.trim();

            // Client-side minimum-length check (server re-validates too --
            // NEVER trust client-side validation alone for security/integrity)
            if (text.length < 20) {
                event.preventDefault();
                event.stopPropagation();
                newsTextarea.classList.add("is-invalid");
                return;
            }

            newsTextarea.classList.remove("is-invalid");

            // Show loading state so the user knows their request is
            // being processed -- prevents confusing double submissions
            // on slower model-loading requests.
            predictBtn.setAttribute("disabled", "true");
            predictBtnText.innerHTML = '<i class="fa-solid fa-spinner fa-spin me-1"></i>Analyzing...';
            predictSpinner.classList.remove("d-none");
        });
    }

    // ----------------------------------------------------------------
    // 4. Delete confirmation -- single record (history.html)
    // ----------------------------------------------------------------
    document.querySelectorAll(".delete-form").forEach(function (form) {
        form.addEventListener("submit", function (event) {
            const confirmed = confirm("Delete this prediction record? This action cannot be undone.");
            if (!confirmed) {
                event.preventDefault();
            }
        });
    });

    // ----------------------------------------------------------------
    // 5. Delete confirmation -- clear ALL history (history.html)
    // ----------------------------------------------------------------
    const clearAllForm = document.getElementById("clearAllForm");
    if (clearAllForm) {
        clearAllForm.addEventListener("submit", function (event) {
            const confirmed = confirm(
                "Are you sure you want to delete ALL prediction history? This action cannot be undone."
            );
            if (!confirmed) {
                event.preventDefault();
            }
        });
    }

    // ----------------------------------------------------------------
    // 6. History page: client-side search + Fake/Real filter
    //    (No extra Flask route needed -- filters rows already
    //    rendered server-side from history.html's Jinja loop.)
    // ----------------------------------------------------------------
    const historySearch = document.getElementById("historySearch");
    const historyFilter = document.getElementById("historyFilter");
    const historyTable = document.getElementById("historyTable");
    const noResultsRow = document.getElementById("noResultsRow");

    function applyHistoryFilters() {
        if (!historyTable) return;

        const searchTerm = (historySearch?.value || "").toLowerCase().trim();
        const filterValue = historyFilter?.value || "ALL";
        const rows = historyTable.querySelectorAll("tbody tr");
        let visibleCount = 0;

        rows.forEach(function (row) {
            const rowText = row.textContent.toLowerCase();
            const rowPrediction = row.getAttribute("data-prediction");

            const matchesSearch = searchTerm === "" || rowText.includes(searchTerm);
            const matchesFilter = filterValue === "ALL" || rowPrediction === filterValue;

            const isVisible = matchesSearch && matchesFilter;
            row.classList.toggle("d-none", !isVisible);
            if (isVisible) visibleCount++;
        });

        if (noResultsRow) {
            noResultsRow.classList.toggle("d-none", visibleCount > 0);
        }
    }

    if (historySearch) historySearch.addEventListener("input", applyHistoryFilters);
    if (historyFilter) historyFilter.addEventListener("change", applyHistoryFilters);

    // ----------------------------------------------------------------
    // 7. Auto-dismiss flash messages after 5 seconds
    // ----------------------------------------------------------------
    document.querySelectorAll(".alert").forEach(function (alertEl) {
        setTimeout(function () {
            const bsAlert = bootstrap.Alert.getOrCreateInstance(alertEl);
            bsAlert.close();
        }, 5000);
    });

});
