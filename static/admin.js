// Ask before deleting a user or resetting a password. The server refuses a
// delete that was not confirmed here.
document.querySelectorAll("form[data-confirm]").forEach(form =>
  form.addEventListener("submit", e => {
    if (!confirm(form.dataset.confirm)) {
      e.preventDefault();
      return;
    }
    if (form.elements.confirm) form.elements.confirm.value = "yes";
  })
);
