// Simulated Brownian paths for the homepage and documentation.
(() => {
  const stage = document.querySelector('.market')
  const guide = stage.classList.contains('guide-paths')
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')

  function normal() {
    return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random())
  }

  // Only the newest segment grows. Completed quotes stay fixed until the
  // trace reaches the edge and fades out. Stagger the independent runs.
  function trace(x, y, span, color, width, initialAge, count, tick, advance, hold = 1.6) {
    const step = span / count
    let age = initialAge * count * tick
    let history, index, last, next

    function reset() {
      index = 0
      last = y
      next = advance(last, index)
      history = new Path2D()
      history.moveTo(x, y)
    }
    reset()

    return (ctx, elapsed, opacity) => {
      age += elapsed
      const fade = age - count * tick
      if (fade >= hold + 1.6) {
        age = 0
        reset()
      }
      const sample = Math.min(age / tick, count)
      while (index + 1 <= sample) {
        index++
        last = next
        history.lineTo(x + step * index, last)
        next = advance(last, index)
      }
      const px = x + step * sample
      const py = last + (next - last) * (sample - index)
      ctx.globalAlpha = opacity * Math.min(1, age * 2, Math.max(0, (hold + 1.6 - fade) / 1.6))
      ctx.strokeStyle = color
      ctx.lineWidth = width
      ctx.stroke(history)
      ctx.beginPath()
      ctx.moveTo(x + step * index, last)
      ctx.lineTo(px, py)
      ctx.stroke()
      ctx.beginPath()
      ctx.arc(px, py, width * 1.9, 0, Math.PI * 2)
      ctx.fillStyle = color
      ctx.fill()
    }
  }

  // Each path runs across the entire viewport with constant volatility.
  function backdrop(ctx, w, h) {
    const count = Math.max(180, Math.min(680, Math.round(w / 2.6)))
    const duration = 16
    const tick = duration / count
    const stepSigma = .044 * h * Math.sqrt(tick)
    const advance = value => value + stepSigma * normal()
    const ink = ctx.createLinearGradient(0, 0, w, 0)
    if (guide) {
      // Fade the strokes behind the reading column without a full-screen CSS mask.
      const edge = w <= 800 ? .13 : .29
      const text = w <= 800 ? .13 : .116
      ink.addColorStop(0, `rgba(0,134,157,${edge})`)
      ink.addColorStop(.3, `rgba(62,127,172,${text})`)
      ink.addColorStop(w <= 1160 ? .9 : .72, `rgba(148,100,158,${text})`)
      ink.addColorStop(1, `rgba(206,71,127,${w <= 1160 ? .13 : edge})`)
    } else {
      ink.addColorStop(0, '#61e9ffd0')
      ink.addColorStop(.3, '#61e9ffad')
      ink.addColorStop(.7, '#ff76b7bc')
      ink.addColorStop(1, '#ff76b7')
    }
    const runs = guide ? 16 : 12
    return Array.from({length: runs}, (_, i) => {
      const start = guide ? h * (i + .5) / runs : h * (.52 + .045 * (i - 5.5))
      // Stagger the leading points so some paths have already emerged on the right.
      const age = ((i * 5) % runs + .55) / (runs * .75)
      return trace(0, start, w, ink, i % 4 === 1 ? 1.5 : 1, age, count, tick, advance, duration / 3 - 1.6)
    })
  }

  function panel(canvas) {
    const inside = canvas.classList.contains('inside')
    const {width, height} = canvas.getBoundingClientRect()
    if (!width || !height) return null
    // Keep small HiDPI canvases sharp and limit supersampling on large screens.
    let ratio = Math.min(devicePixelRatio, 2)
    if (guide && ratio > 1) {
      ratio = Math.min(ratio, Math.max(1, Math.sqrt(6_000_000 / (width * height))))
    }
    canvas.width = Math.round(width * ratio)
    canvas.height = Math.round(height * ratio)
    const ctx = canvas.getContext('2d')
    let paths = []
    const w = inside ? 406 : width
    const h = inside ? 138 : height
    ctx.scale(canvas.width / w, canvas.height / h)
    ctx.lineJoin = ctx.lineCap = 'round'
    if (inside) {
      // Match the two translated groups in the logo SVG.
      ctx.translate(11, 44)
      ctx.clip(new Path2D(stage.querySelector('clipPath path').getAttribute('d')))
      for (let i = 0; i < 9; i++) {
        paths.push(trace(160, -5 + 6.5 * i, 199,
          i % 3 === 0 ? '#36114573' : '#ffffff94', .72, ((i * 5) % 9 + .8) / 9,
          212, .09, value => value + 3.1 * Math.sqrt(.09) * normal()))
      }
    } else {
      paths = backdrop(ctx, w, h)
    }
    return elapsed => {
      ctx.clearRect(inside ? 158 : 0, inside ? -22 : 0, w, h)
      paths.forEach((draw, i) => draw(ctx, elapsed, inside ? 1 : i % 4 === 1 ? .77 : .36))
    }
  }

  let panels = [], visible = false, previous = 0, request
  function animate(time) {
    // Follow the display refresh rate. Elapsed time controls speed, not frame count.
    const elapsed = previous ? Math.min((time - previous) / 1000, .1) : 0
    previous = time
    for (const draw of panels) draw(guide ? elapsed * .55 : elapsed)
    request = requestAnimationFrame(animate)
  }
  function sync() {
    cancelAnimationFrame(request)
    previous = 0
    if (visible && !document.hidden && !reduced.matches && panels.length) {
      request = requestAnimationFrame(animate)
    }
  }
  function layout() {
    panels = reduced.matches ? [] : Array.from(stage.querySelectorAll('canvas'), panel).filter(Boolean)
    stage.classList.toggle('live', panels.length > 0)
    sync()
  }
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    sync()
  }).observe(stage)
  new ResizeObserver(layout).observe(stage)
  document.addEventListener('visibilitychange', sync)
  reduced.addEventListener('change', layout)
  layout()
})()
