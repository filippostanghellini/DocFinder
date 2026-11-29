/* DocFinder site: direct downloads, mobile docs nav, copy buttons. */
(function () {
  var ASSETS = {
    mac: "https://github.com/filippostanghellini/DocFinder/releases/latest/download/DocFinder-macOS.dmg",
    win: "https://github.com/filippostanghellini/DocFinder/releases/latest/download/DocFinder-Windows-Setup.exe",
    linux: "https://github.com/filippostanghellini/DocFinder/releases/latest/download/DocFinder-Linux-x86_64.AppImage"
  };
  var OSNAME = { mac: "macOS", win: "Windows", linux: "Linux" };
  if (document.querySelector(".df-home")) {
    document.body.classList.add("df-home-active");
  }

  var platform = (
    (navigator.userAgentData && navigator.userAgentData.platform) ||
    navigator.platform ||
    ""
  ).toLowerCase();
  var os = platform.indexOf("mac") >= 0 ? "mac" : platform.indexOf("win") >= 0 ? "win" : "linux";

  document.querySelectorAll("[data-dl]").forEach(function (a) {
    a.href = ASSETS[os];
  });
  document.querySelectorAll("[data-dl-label]").forEach(function (el) {
    el.textContent = el.dataset.dlLabel.replace("{os}", OSNAME[os]);
  });

  var select = document.querySelector("[data-doc-select]");
  if (select) {
    Array.prototype.forEach.call(select.options, function (option) {
      if (option.value === location.pathname) select.value = option.value;
    });
    select.addEventListener("change", function () {
      location.href = select.value;
    });
  }

  document.querySelectorAll(".code-head button").forEach(function (button) {
    button.addEventListener("click", function () {
      var pre = button.closest(".code").querySelector("pre");
      if (!pre) return;
      var text = pre.innerText;
      var done = function () {
        var old = button.textContent;
        button.textContent = "Copied";
        setTimeout(function () {
          button.textContent = old;
        }, 1200);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done);
      } else {
        var area = document.createElement("textarea");
        area.value = text;
        document.body.appendChild(area);
        area.select();
        document.execCommand("copy");
        area.remove();
        done();
      }
    });
  });
})();
