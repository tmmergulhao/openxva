// Native scrolling supports touch and keyboard; buttons move by one tutorial.
(() => {
  const rail = document.querySelector('#lessons')
  const controls = document.querySelector('.scroll-controls')
  const [previous, next] = controls.querySelectorAll('button')
  function update() {
    const end = rail.scrollWidth - rail.clientWidth
    controls.hidden = end <= 1
    previous.disabled = rail.scrollLeft <= 1
    next.disabled = rail.scrollLeft >= end - 1
  }
  function move(direction) {
    const [first, second] = rail.children
    rail.scrollBy({left: direction * (second.offsetLeft - first.offsetLeft),
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'})
  }
  previous.addEventListener('click', () => move(-1))
  next.addEventListener('click', () => move(1))
  rail.addEventListener('scroll', update)
  new ResizeObserver(update).observe(rail)
  update()
})()
