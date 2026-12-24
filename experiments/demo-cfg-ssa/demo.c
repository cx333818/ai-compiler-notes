int demo(int n) {
  int acc = 0;
  for (int i = 0; i < n; i++) {
    if (i > 5)
      acc = acc + i;
    else
      acc = acc + 1;
  }
  return acc;
}
