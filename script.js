/* ==========================================================================
   Interactive Frontend Functionality - Boston Housing AI Lab
   ========================================================================== */

document.addEventListener('DOMContentLoaded', () => {
  // --- Navigation & Scroll Behavior ---
  const sections = document.querySelectorAll('section');
  const navLinks = document.querySelectorAll('.nav-link');
  const hamburger = document.querySelector('.hamburger');
  const navMenu = document.querySelector('.nav-menu');

  // Set active link based on current page URL
  const currentPath = window.location.pathname;
  const currentPage = currentPath.split('/').pop();

  navLinks.forEach(link => {
    link.classList.remove('active');
    const linkHref = link.getAttribute('href');
    if (currentPage === '' || currentPage === 'index.html') {
      if (linkHref === 'index.html' || linkHref === '' || linkHref === '#') {
        link.classList.add('active');
      }
    } else {
      if (linkHref === currentPage) {
        link.classList.add('active');
      }
    }
  });

  // Hamburger Menu Toggle
  hamburger.addEventListener('click', () => {
    navMenu.style.display = navMenu.style.display === 'flex' ? 'none' : 'flex';
    if (navMenu.style.display === 'flex') {
      navMenu.style.position = 'absolute';
      navMenu.style.top = '100%';
      navMenu.style.left = '0';
      navMenu.style.width = '100%';
      navMenu.style.flexDirection = 'column';
      navMenu.style.background = 'rgba(248, 250, 252, 0.98)';
      navMenu.style.padding = '1rem 2rem';
      navMenu.style.borderBottom = '1px solid var(--glass-border)';
      navMenu.style.gap = '1.25rem';
    }
  });

  // Close menu on link click (mobile)
  navLinks.forEach(link => {
    link.addEventListener('click', () => {
      if (window.innerWidth <= 768) {
        navMenu.style.display = 'none';
      }
    });
  });


  // --- Live House Price Simulator (Standardized Regressor Model 4) ---
  
  // Model Weights (Final Deployed Model coefficients refitted on full data)
  const intercept = 22.532806;
  const coefficients = {
    crim: -0.928068,
    zn: 1.081566,
    indus: 0.140900,
    chas: 0.681740,
    nox: -2.056718,
    rm: 2.674230,
    age: 0.019466,
    dis: -3.104044,
    rad: 2.662218,
    tax: -2.076782,
    ptratio: -2.060607,
    b: 0.849269,
    lstat: -3.737338
  };

  // Preprocessor stats: Mean and Standard Deviation (std with ddof=0)
  const scalingStats = {
    crim: { mean: 3.613523557312254, std: 8.59304135129577 },
    zn: { mean: 11.363636363636363, std: 23.29939569476613 },
    indus: { mean: 11.13677865612648, std: 6.853570583390874 },
    chas: { mean: 0.0691699604743083, std: 0.2537429349603471 },
    nox: { mean: 0.5546950592885376, std: 0.11576311540656137 },
    rm: { mean: 6.284634387351779, std: 0.7019225143345689 },
    age: { mean: 68.57490118577076, std: 28.121032570236867 },
    dis: { mean: 3.795042687747036, std: 2.1036283563444593 },
    rad: { mean: 9.549407114624506, std: 8.698651117790636 },
    tax: { mean: 408.2371541501976, std: 168.37049503938118 },
    ptratio: { mean: 18.455533596837945, std: 2.1628051914821365 },
    b: { mean: 356.6740316205534, std: 91.20460745217277 },
    lstat: { mean: 12.653063241106722, std: 7.134001636650485 }
  };

  // Fixed Default values for inputs not controlled by sliders
  const defaultInputs = {
    zn: 12.5,
    indus: 7.8,
    age: 65.0,
    rad: 4,
    b: 396.9
  };

  // Get DOM elements for inputs
  const inputs = {
    rm: document.getElementById('slide-rm'),
    lstat: document.getElementById('slide-lstat'),
    ptratio: document.getElementById('slide-ptratio'),
    nox: document.getElementById('slide-nox'),
    dis: document.getElementById('slide-dis'),
    tax: document.getElementById('slide-tax'),
    crim: document.getElementById('slide-crim'),
    chas: document.getElementById('slide-chas')
  };

  // Value display labels
  const labels = {
    rm: document.getElementById('val-rm'),
    lstat: document.getElementById('val-lstat'),
    ptratio: document.getElementById('val-ptratio'),
    nox: document.getElementById('val-nox'),
    dis: document.getElementById('val-dis'),
    tax: document.getElementById('val-tax'),
    crim: document.getElementById('val-crim')
  };

  const predictedPriceLabel = document.getElementById('predicted-price');

  // Perform price calculation
  const calculatePrice = () => {
    // 1. Gather all feature values
    const currentValues = {};

    // Slider inputs
    for (const key in inputs) {
      currentValues[key] = parseFloat(inputs[key].value);
    }

    // Add fixed default inputs
    for (const key in defaultInputs) {
      currentValues[key] = defaultInputs[key];
    }

    // 2. Standardize features: z = (x - mean) / std
    const standardizedValues = {};
    for (const key in currentValues) {
      const val = currentValues[key];
      const mean = scalingStats[key].mean;
      const std = scalingStats[key].std;
      standardizedValues[key] = (val - mean) / std;
    }

    // 3. Compute predicted medv: intercept + sum(z * weight)
    let prediction = intercept;
    for (const key in coefficients) {
      prediction += standardizedValues[key] * coefficients[key];
    }

    // Clamp value to prevent negative housing prices
    if (prediction < 0) {
      prediction = 0;
    }

    // 4. Update the UI ($1000s scaling)
    const formattedPrice = (prediction * 1000).toLocaleString('en-US', {
      style: 'currency',
      currency: 'USD',
      minimumFractionDigits: 2,
      maximumFractionDigits: 2
    });
    
    predictedPriceLabel.textContent = formattedPrice;
  };

  // Attach event listeners to all sliders (only if simulator elements exist on page)
  if (inputs.rm) {
    for (const key in inputs) {
      if (inputs[key]) {
        inputs[key].addEventListener('input', () => {
          // Update text label if it exists
          if (labels[key]) {
            labels[key].textContent = inputs[key].value;
          }
          calculatePrice();
        });
      }
    }

    // Initial Calculation
    calculatePrice();
  }
});
